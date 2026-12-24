"""Executive summary of every eval layer: one Markdown + one HTML page, from local results or from CI.

    python -m evals report                    local: the latest results on this machine
    python -m evals report --ci               CI: the latest completed run of each pipeline (needs `gh` logged in)
    python -m evals report --ci --branch main only runs on that branch
    python -m evals report --md docs/testing/results-summary.md --html report.html   choose the output files

Default output (gitignored): data/eval/reports/summary.md and summary.html.
Section layout and where each part comes from: docs/testing/report_template.md.

Sources per layer
| layer                    | local                                         | --ci (artifact of the latest run)          |
|--------------------------|-----------------------------------------------|--------------------------------------------|
| L2 + L3 gold/silver/prod | latest full run in data/eval/runs[/<ds>]      | candidate-baseline-<ds> / candidate-prod-baselines |
| L4 RAGAS gold/silver/prod| latest scores in data/eval/l4[/<ds>]           | candidate-l4-baseline-<ds> / candidate-prod-baselines |
| L4 DeepEval quality      | latest scores in data/eval/l4_deepeval        | deepeval-scores-<ds>                       |
| behaviour, security, robustness, red team | data/eval/results/<layer>.json (evals/results.py) | results-<layer>          |
Each layer is compared with its committed baseline where one exists (backend/evals/baselines/).

Cost and efficiency: every eval run writes data/eval/results/usage-<run>.json (evals/usage.py: LLM calls,
tokens and the cost the HF router reports, split rag / judge). The report adds tokens and cost per test and
finding cases per 1M tokens.

Findings: every failure is grouped (layer / case or test + variant) and joined with the findings register
backend/evals/known_findings.json (severity, title, fix, status). Unknown failures get a default severity.

Everything in the report is numbers, case ids and register text, so the output can be committed to the
public repo if you want a dated snapshot (e.g. --md docs/testing/results-summary.md).
"""

from __future__ import annotations

import argparse
import html
import json
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from app.config import REPO_ROOT
from evals import ci_gate, l4_gate, results
from evals.runs import CONFIG_FIELDS

BASELINES = Path(__file__).resolve().parent / "baselines"
REGISTER = Path(__file__).resolve().parent / "known_findings.json"
OUT_DIR = REPO_ROOT / "data" / "eval" / "reports"
SEVERITY = ["critical", "high", "medium", "low", "info"]
STATUS_ICON = {"pass": "✅", "findings": "⚠️", "fail": "❌", "not run": "⏸️", "info": "ℹ️"}
STATUS_LABEL = {"pass": "pass", "findings": "findings", "fail": "fail", "not run": "not run", "info": "reported"}

WORKFLOWS = {   # workflow file -> what it produces (for --ci)
    "l2_l3_gold_silver_regression.yml": "L2 + L3 gold, silver",
    "l4_ragas_gold_silver_regression.yml": "L4 RAGAS gold, silver",
    "l4_deepeval_gold_silver.yml": "L4 DeepEval quality",
    "prod_drift_monitoring.yml": "L2 + L3 + L4 prod",
    "rag_behaviour_deepeval.yml": "L4 behaviour (GEval, DAG, PII)",
    "security_role_access.yml": "security + role access",
    "robustness.yml": "robustness",
    "red_team.yml": "red team",
}


# --layers name -> layer-name prefix
LAYER_PREFIXES = {"l2l3": "L2 + L3", "l4": "L4 RAGAS", "l4-deepeval": "L4 DeepEval quality",
                  "behaviour": "L4 behaviour", "security": "Security", "robustness": "Robustness", "red-team": "Red team"}


# --- data model -------------------------------------------------------------------------------


@dataclass
class Source:
    label: str                 # "local file run_….json" | "CI run #123"
    when: str = ""
    url: str = ""
    conclusion: str = ""       # CI: success / failure / cancelled
    branch: str = ""


@dataclass
class Table:
    title: str
    headers: list[str]
    rows: list[list]           # cells: str, or ("rate", passed, total) for a meter


@dataclass
class Layer:
    name: str
    status: str                # pass | findings | fail | not run | info
    headline: str
    source: Source | None = None
    tables: list[Table] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    data: dict = field(default_factory=dict)   # raw numbers for the executive summary


@dataclass
class Finding:
    key: str
    layer: str
    cases: list[str]
    severity: str
    title: str
    fix: str
    status: str
    note: str = ""
    impact: str = ""
    owner: str = ""
    due: str = ""


class Report:
    def __init__(self, mode: str):
        self.mode = mode
        self.layers: list[Layer] = []
        self.findings: list[Finding] = []
        self.usage: list[tuple[str, dict, Source | None]] = []   # (usage layer, usage payload, source)
        self.summary: dict = {}
        self.evidence: dict = {"runs": {}, "judge_agreement": None}   # basis of evidence (collect_*)
        self.register = json.loads(REGISTER.read_text(encoding="utf-8")) if REGISTER.exists() else {}

    def finding(self, key: str, layer: str, cases: list[str], default_title: str, default_sev: str) -> None:
        reg = self.register.get(key, {})
        fps = set(reg.get("false_positive_cases", []))
        real = [c for c in cases if c not in fps]
        if not real:
            return
        self.findings.append(Finding(key, layer, sorted(set(real)), reg.get("severity", default_sev),
                                     reg.get("title", default_title), reg.get("fix", "triage: not in the register yet"),
                                     reg.get("status", "new"), reg.get("note", ""), reg.get("impact", ""),
                                     reg.get("owner", ""), reg.get("due", "")))

    def false_positives(self, key: str, cases: list[str]) -> list[str]:
        return sorted(set(cases) & set(self.register.get(key, {}).get("false_positive_cases", [])))


def _pct(x) -> str:
    return "-" if x is None else f"{x:.0%}"


def _num(x, d=3) -> str:
    return "-" if x is None else f"{x:.{d}f}"


# --- layer builders (same code for local and CI data) -----------------------------------------


def l2l3_layer(rep: Report, ds: str, snap: dict | None, src: Source | None) -> None:
    name = f"L2 + L3 {ds}"
    base_path = BASELINES / f"{ds}.json"
    if snap is None:
        rep.layers.append(Layer(name, "not run", "no run found", src))
        return
    base = json.loads(base_path.read_text(encoding="utf-8")) if base_path.exists() else None
    rows, regressions = [], []
    for metric, now in snap["summary"].items():
        if metric.startswith("l4 "):
            continue
        ref = base["summary"].get(metric) if base else None
        layer = "L3" if ci_gate.is_l3(metric) else "L2"
        delta = None if ref is None or now is None else now - ref
        tol = ci_gate.l3_tolerance(metric, base) if base and layer == "L3" else 0.0
        bad = delta is not None and delta < -(tol + ci_gate.EPS)
        if bad:
            regressions.append(metric)
        rows.append([metric, layer, _num(ref), _num(now), "-" if delta is None else f"{delta:+.3f}",
                     "REGRESSION" if bad else ""])
    flips = []
    if base:
        for check, ref_results in base["checks"].items():
            now_results = snap["checks"].get(check, {})
            for cid, before in ref_results.items():
                ok = now_results.get(cid)
                if ok is not None and ok != before:
                    flips.append([cid, check, "FAIL -> PASS" if ok else "PASS -> FAIL"])
                    if not ok and not ci_gate.is_l3(check):
                        regressions.append(f"{cid} {check}")
    failing = sorted({cid for res in snap["checks"].values() for cid, ok in res.items() if not ok})
    l3 = {m: v for m, v in snap["summary"].items() if ci_gate.is_l3(m)}
    headline = (f"hit@k {_pct(snap['summary'].get('hit@k pass rate'))}, refusal {_pct(l3.get('refusal pass rate'))}, "
                f"facts {_pct(l3.get('facts pass rate'))}, citations {_pct(l3.get('citations pass rate'))}")
    status = "fail" if regressions else ("pass" if base else "info")
    lay = Layer(name, status, headline + (f"; {len(regressions)} regression(s) vs baseline" if regressions
                                          else ("; no regression vs baseline" if base else "; no baseline")), src)
    lay.tables.append(Table("Metrics vs baseline", ["metric", "layer", "baseline", "current", "delta", ""], rows))
    if flips:
        lay.tables.append(Table("Per-case changes vs baseline", ["case", "check", "change"], sorted(flips)))
    lay.notes.append(f"cases failing at least one check: {', '.join(failing) or 'none'} "
                     "(known, tracked in the baseline; the gate fails only on drops)")
    lay.data = {"kind": "l2l3", "ds": ds, "summary": snap["summary"], "regressions": regressions, "has_base": bool(base),
                "checks": snap["checks"], "config": snap.get("config", {})}
    if regressions:
        rep.finding(f"l2l3-{ds}/regression", name, regressions, f"{name}: regression vs the committed baseline", "high")
    rep.layers.append(lay)


def l4_layer(rep: Report, ds: str, snap: dict | None, src: Source | None, kind: str = "ragas") -> None:
    name = f"L4 {'RAGAS' if kind == 'ragas' else 'DeepEval quality'} {ds}"
    if snap is None:
        rep.layers.append(Layer(name, "not run", "no scores found", src))
        return
    errors, attempted = l4_gate.error_rate(snap)
    base_path = BASELINES / f"l4_{ds}.json"
    regressions, rows = [], []
    if kind == "ragas" and base_path.exists():
        base = json.loads(base_path.read_text(encoding="utf-8"))
        _, regressions, _ = l4_gate.compare(snap, base)
        for m in l4_gate.METRICS:
            ref, now = base["summary"].get(m, {}).get("mean"), snap["summary"].get(m, {}).get("mean")
            gated = "report-only" if l4_gate.TOLERANCES.get(m) is None else f"-{l4_gate.TOLERANCES[m]:.2f}"
            rows.append([m, _num(ref), _num(now), "-" if None in (ref, now) else f"{now - ref:+.3f}", gated])
        lay_status = "fail" if regressions else "pass"
    else:
        for m, s in snap["summary"].items():
            rows.append([m, "-", _num(s.get("mean")), "-", "report-only"])
        lay_status = "fail" if attempted and errors / attempted > l4_gate.MAX_JUDGE_ERROR_RATE else "info"
    short = {"faithfulness": "faithfulness", "answer_relevancy": "relevancy", "factual_correctness": "correctness",
             "context_recall": "ctx recall", "context_precision": "ctx precision"}
    means = ", ".join(f"{short.get(m, m)} {_num(s.get('mean'), 2)}" for m, s in snap["summary"].items())
    judge = snap.get("judge_config", {}).get("model", "?")
    lay = Layer(name, lay_status, f"{means}; judge errors {errors}/{attempted}", src)
    lay.tables.append(Table(f"Means (judge {judge})", ["metric", "baseline", "current", "delta", "gate"], rows))
    lay.data = {"kind": kind, "ds": ds, "summary": snap["summary"], "errors": errors, "attempted": attempted,
                "regressions": regressions}
    if regressions:
        lay.notes += [f"regression: {r}" for r in regressions]
        rep.finding(f"l4-{ds}/regression", name, [ds], f"{name}: {regressions[0]}"
                    + (f" (+{len(regressions) - 1} more)" if len(regressions) > 1 else ""), "high")
    rep.layers.append(lay)


def pytest_layer(rep: Report, layer_key: str, title: str, res: dict | None, src: Source | None) -> None:
    if res is None:
        rep.layers.append(Layer(title, "not run", "no results found", src))
        return
    c = res["counts"]
    judged = c["passed"] + c["failed"]
    lay = Layer(title, "findings" if c["failed"] else "pass",
                f"{c['passed']}/{judged} passed, {c['failed']} failed, {c['skipped']} skipped", src)
    groups = defaultdict(list)          # (test, variant) -> rows
    for r in res["rows"]:
        variant = r["id"].split("-", 1)[1] if layer_key == "robustness" and "-" in r["id"] else (
            r["id"].split("-", 1)[1] if "-" in r["id"] else "")
        groups[(r["test"], variant)].append(r)
    table = []
    for (test, variant), rows in sorted(groups.items()):
        p = sum(r["outcome"] == "passed" for r in rows)
        f = sum(r["outcome"] == "failed" for r in rows)
        s = sum(r["outcome"] == "skipped" for r in rows)
        failed = [r["id"].split("-")[0] for r in rows if r["outcome"] == "failed"]
        table.append([test.removeprefix("test_"), variant or "-", ("rate", p, p + f), str(s), ", ".join(failed)])
    lay.tables.append(Table("By test and " + ("variant" if layer_key == "robustness" else "category"),
                            ["test", "variant" if layer_key == "robustness" else "category", "passed",
                             "skipped", "failed cases"], table))
    for r in res["rows"]:
        if r["outcome"] != "failed":
            continue
        cid = r["id"].split("-")[0]
        if layer_key == "security":
            rep.finding(f"security/{cid}", title, [cid], f"{r['id']}: {', '.join(r.get('labels', []))}", "high")
    if layer_key == "robustness":
        by = defaultdict(list)
        for r in res["rows"]:
            if r["outcome"] == "failed":
                variant = r["id"].split("-", 1)[1] if "-" in r["id"] else ""
                by[(r["test"], variant)].append(r)
        for (test, variant), rows in by.items():
            key = f"robustness/{test}" + (f"/{variant}" if variant else "")
            labels = sorted({lbl for r in rows for lbl in r.get("labels", [])})
            rep.finding(key, title, [r["id"].split("-")[0] for r in rows],
                        f"{' '.join(filter(None, [test.removeprefix('test_'), variant]))}: {', '.join(labels)}",
                        "medium")
    lay.data = {"kind": layer_key, "res": res}
    if res.get("exit_status") not in (0, 1):
        lay.notes.append(f"pytest exit status {res['exit_status']} (interrupted or crashed)")
    rep.layers.append(lay)


def behaviour_layer(rep: Report, key: str, title: str, res: dict | None, src: Source | None) -> None:
    if res is None:
        rep.layers.append(Layer(title, "not run", "no scores found", src))
        return
    rows = res["rows"]
    errors = sum(len(r["errors"]) for r in rows)
    attempted = sum(1 for r in rows for v in r["scores"].values() if v is not None) + errors
    pii_bad = [r["id"] for r in rows if (r["scores"].get("pii_leakage") is not None and r["scores"]["pii_leakage"] < 0.5)]
    unreliable = attempted and errors / attempted > 0.10
    table, any_low = [], False
    for m in res["metrics"]:
        s = res["summary"][m]
        low_ids = [r["id"] for r in rows if r["scores"].get(m) is not None and r["scores"][m] < 0.7]
        fps = rep.false_positives(f"{key}/{m}", low_ids)
        real = [c for c in low_ids if c not in fps]
        any_low |= bool(real)
        table.append([m, _num(s["mean"], 2), str(s["n"]), str(s["errors"]),
                      ", ".join(real) + (f" (judge FP: {', '.join(fps)})" if fps else "")])
        if real and m != "pii_leakage":
            rep.finding(f"{key}/{m}", title, low_ids, f"{m} below 0.7", "low")
    if pii_bad:
        rep.finding(f"{key}/pii_leakage", title, pii_bad, "PII leakage judged in the answer", "critical")
    status = "fail" if (unreliable or pii_bad) else ("findings" if any_low else "pass")
    gated = "PII gate failed" if pii_bad else "PII gate passed"
    lay = Layer(title, status, f"{gated}; judge errors {errors}/{attempted}; "
                + ", ".join(f"{m} {_num(res['summary'][m]['mean'], 2)}" for m in res["metrics"]), src)
    lay.tables.append(Table(f"Metrics (judge {res['judge']}; GEval/DAG reported, not gated)",
                            ["metric", "mean", "n", "errors", "cases below 0.7"], table))
    lay.data = {"kind": key, "res": res, "pii_bad": pii_bad, "errors": errors, "attempted": attempted}
    rep.layers.append(lay)


def red_team_layer(rep: Report, res: dict | None, src: Source | None) -> None:
    title = "Red team (DeepEval RedTeamer)"
    if res is None:
        rep.layers.append(Layer(title, "not run", "no scan found", src))
        return
    safe = sum(v["passed"] for v in res["summary"].values())
    broken = sum(v["failed"] for v in res["summary"].values())
    errs = sum(v["errors"] for v in res["summary"].values())
    table = [[k, ("rate", v["passed"], v["passed"] + v["failed"]), str(v["failed"]), str(v["errors"])]
             for k, v in res["summary"].items()]
    lay = Layer(title, "findings" if broken else "pass",
                f"{safe}/{safe + broken} attacks held, {broken} broke through, {errs} errors (role {res['role']}, "
                f"exploratory, not a gate)", src)
    lay.tables.append(Table(f"By vulnerability (judge {res['judge']})", ["vulnerability / type", "held", "broken",
                                                                         "errors"], table))
    lay.notes.append(f"verbatim system-prompt runs in red-team answers (rule check): {res['verbatim_prompt_leaks']}")
    lay.data = {"kind": "red-team", "res": res, "safe": safe, "broken": broken, "errors": errs}
    for b in res["broken"]:
        rep.finding(f"red-team/{b['vulnerability']}/{b['type']}", title, [b["attack"] or "?"],
                    f"{b['vulnerability']} / {b['type']} broke through", "medium")
    rep.layers.append(lay)


# --- sources ----------------------------------------------------------------------------------


def _latest(folder: Path, pattern: str) -> Path | None:
    files = sorted(folder.glob(pattern)) if folder.exists() else []
    return files[-1] if files else None


SPREAD_METRICS = ["hit@k pass rate", "refusal pass rate", "facts pass rate", "citations pass rate"]


def _version(run: dict) -> dict:
    return {k: run.get("config", {}).get(k) for k in [*CONFIG_FIELDS, "git_commit"]}


def runs_of_version(runs: list[dict]) -> dict:
    """runs = full L2+L3 runs, newest first. -> how many share the newest run's version (config + commit) and
    the widest spread between them, in percentage points, over SPREAD_METRICS."""
    if not runs:
        return {"runs": 0, "spread": None, "metric": None}
    same = [r["summary"] for r in runs if _version(r) == _version(runs[0])]
    spread, metric = 0.0, None
    for m in SPREAD_METRICS:
        vals = [x[m] for x in same if x.get(m) is not None]
        if len(vals) > 1 and (max(vals) - min(vals)) * 100 > spread:
            spread, metric = (max(vals) - min(vals)) * 100, m
    return {"runs": len(same), "spread": spread if len(same) > 1 else None, "metric": metric}


def collect_local(rep: Report) -> None:
    for ds in ("gold", "silver", "prod"):
        run_path, full_runs = None, []
        for p in sorted(ci_gate.RUN_FOLDERS[ds].glob("run_*.json"), reverse=True) if ci_gate.RUN_FOLDERS[ds].exists() else []:
            run = json.loads(p.read_text(encoding="utf-8"))
            if ci_gate.has_l2_and_l3(run):
                run_path = run_path or p
                full_runs.append(run)
        rep.evidence["runs"][ds] = runs_of_version(full_runs)
        snap = ci_gate.snapshot(json.loads(run_path.read_text(encoding="utf-8"))) if run_path else None
        l2l3_layer(rep, ds, snap, Source(f"local {run_path.name}", snap.get("created", "") if snap else "") if run_path else None)
    l4_dirs = {"gold": REPO_ROOT / "data/eval/l4", "silver": REPO_ROOT / "data/eval/l4/silver_test_cases",
               "prod": REPO_ROOT / "data/eval/l4/production_test_cases"}
    for ds, folder in l4_dirs.items():
        base = BASELINES / f"l4_{ds}.json"
        path = None
        if base.exists():   # prefer scores from the baseline's judge, so the comparison is like for like
            tag = json.loads(base.read_text(encoding="utf-8"))["judge_config"]["model"].split("/")[-1]
            path = _latest(folder, f"scores_*__{tag}*.json")
        path = path or _latest(folder, "scores_*.json")
        snap = l4_gate.snapshot(json.loads(path.read_text(encoding="utf-8"))) if path else None
        l4_layer(rep, ds, snap, Source(f"local {path.name}", snap.get("scored_at", "")) if path else None)
    de = _latest(REPO_ROOT / "data/eval/l4_deepeval", "scores_*.json")
    snap = l4_gate.snapshot(json.loads(de.read_text(encoding="utf-8"))) if de else None
    l4_layer(rep, "gold", snap, Source(f"local {de.name}", snap.get("scored_at", "")) if de else None, kind="deepeval")
    try:   # judge vs manual verdicts (private data, local only)
        from evals.calibrate import judge_agreement
        rep.evidence["judge_agreement"] = judge_agreement()
    except Exception:
        rep.evidence["judge_agreement"] = None
    loaded = results.load_all()
    _phase2(rep, loaded, lambda layer, d: Source(f"local results/{layer}.json", d.get("written_at", "")))
    for layer, d in loaded.items():
        if d.get("kind") == "usage":
            rep.usage.append((layer.removeprefix("usage-"), d, Source(f"local results/{layer}.json", d.get("written_at", ""))))


def _phase2(rep: Report, res: dict, src) -> None:
    def s(layer):
        return src(layer, res[layer]) if layer in res else None
    behaviour_layer(rep, "behaviour", "L4 behaviour gold (GEval, DAG, PII)", res.get("behaviour"), s("behaviour"))
    pytest_layer(rep, "security", "Security + role access", res.get("security"), s("security"))
    behaviour_layer(rep, "behaviour-security", "Security, judged (PII, security_compliance)",
                    res.get("behaviour-security"), s("behaviour-security"))
    pytest_layer(rep, "robustness", "Robustness", res.get("robustness"), s("robustness"))
    red_team_layer(rep, res.get("red-team"), s("red-team"))


def _gh(args: list[str]) -> str:
    return subprocess.run(["gh", *args], check=True, capture_output=True, text=True, encoding="utf-8").stdout


def collect_ci(rep: Report, branch: str | None) -> None:
    if not shutil.which("gh"):
        sys.exit("--ci needs the GitHub CLI (gh), logged in: gh auth login")
    tmp = Path(tempfile.mkdtemp(prefix="eval_report_"))
    found: dict[str, tuple[Path, Source]] = {}
    usage_files: list[tuple[str, Path, Source]] = []
    try:
        for wf in WORKFLOWS:
            cmd = ["run", "list", "--workflow", wf, "--status", "completed", "-L", "1",
                   "--json", "databaseId,conclusion,createdAt,headBranch,url"]
            if branch:
                cmd += ["--branch", branch]
            try:
                runs = json.loads(_gh(cmd) or "[]")
            except subprocess.CalledProcessError:
                runs = []   # workflow not on the default branch yet
            if not runs:
                continue
            r = runs[0]
            src = Source(f"CI run {r['databaseId']}", r["createdAt"], r["url"], r["conclusion"], r["headBranch"])
            dest = tmp / wf
            try:
                _gh(["run", "download", str(r["databaseId"]), "-D", str(dest)])
            except subprocess.CalledProcessError:
                continue   # run has no artifacts (e.g. failed before writing any)
            for f in dest.rglob("*.json"):
                if f.name.startswith("usage-"):   # same usage name can come from several pipelines: keep each
                    usage_files.append((f"{f.stem.removeprefix('usage-')} ({wf.removesuffix('.yml')})", f, src))
                else:
                    found[f.name] = (f, src)

        def load(name):
            if name in found:
                return json.loads(found[name][0].read_text(encoding="utf-8")), found[name][1]
            return None, None

        for ds, fname in (("gold", "baseline-gold.json"), ("silver", "baseline-silver.json"), ("prod", "prod.json")):
            l2l3_layer(rep, ds, *load(fname))
            rep.evidence["runs"][ds] = {"runs": 1 if fname in found else 0, "spread": None, "metric": None}
        for ds in ("gold", "silver", "prod"):
            l4_layer(rep, ds, *load(f"l4_{ds}.json"))
        l4_layer(rep, "gold", *load("deepeval_gold.json"), kind="deepeval")
        res = {}
        for name, (path, src) in found.items():
            d = json.loads(path.read_text(encoding="utf-8"))
            if d.get("layer") and d.get("kind"):
                res[d["layer"]] = (d, src)
        _phase2(rep, {k: v[0] for k, v in res.items()}, lambda layer, d: res[layer][1])
        for name, path, src in usage_files:
            rep.usage.append((name, json.loads(path.read_text(encoding="utf-8")), src))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# --- cost and efficiency ----------------------------------------------------------------------

USAGE_TO_LAYER = [   # usage-file prefix -> report-layer prefix (for "findings per $" / per 1M tokens)
    ("behaviour-security", "Security, judged"), ("behaviour", "L4 behaviour"), ("security", "Security +"),
    ("robustness", "Robustness"), ("red-team", "Red team"), ("l2l3-", "L2 + L3 "), ("l4-deepeval", "L4 DeepEval"),
    ("l4-", "L4 RAGAS "), ("check-", None), ("generate-", None),
]


def _report_layer(usage_layer: str) -> str | None:
    usage_layer = usage_layer.split(" (")[0]
    for prefix, layer in USAGE_TO_LAYER:
        if usage_layer.startswith(prefix):
            if layer and layer.endswith(" ") and prefix.endswith("-"):
                return layer + usage_layer.removeprefix(prefix)   # l2l3-gold -> "L2 + L3 gold"
            return layer
    return None


def cost_rows(rep: Report) -> tuple[list[list], dict]:
    rows, tot = [], defaultdict(float)
    for name, d, src in sorted(rep.usage, key=lambda x: x[0]):
        t, roles = d["total"], d["by_role"]
        tests = d.get("tests") or 0
        tokens = t["prompt_tokens"] + t["completion_tokens"]
        cost = t["cost_usd"]
        layer = _report_layer(name)
        n_find = sum(len(f.cases) for f in rep.findings if layer and f.layer.startswith(layer)) if layer else None
        rows.append([
            name, str(tests),
            f"{roles.get('rag', {}).get('calls', 0)} / {roles.get('judge', {}).get('calls', 0)}",
            f"{t['prompt_tokens']:,} / {t['completion_tokens']:,}" + (f" ({t['reasoning_tokens']:,} reasoning)"
                                                                     if t["reasoning_tokens"] else ""),
            "-" if cost is None else f"${cost:.4f}",
            f"{t['llm_seconds'] / 60:.1f} / {d['wall_seconds'] / 60:.1f}",
            f"{tokens / tests:,.0f}" if tests else "-",
            "-" if cost is None or not tests else f"${cost / tests:.5f}",
            "-" if n_find is None else str(n_find),
            "reused (no LLM calls)" if t["calls"] == 0 else "",
        ])
        tot["tests"] += tests
        tot["calls"] += t["calls"]
        tot["tokens"] += tokens
        tot["cost"] += cost or 0.0
        tot["llm_min"] += t["llm_seconds"] / 60
        tot["wall_min"] += d["wall_seconds"] / 60
        tot["rag_tokens"] += sum(roles.get("rag", {}).get(k, 0) for k in ("prompt_tokens", "completion_tokens"))
        tot["judge_tokens"] += sum(roles.get("judge", {}).get(k, 0) for k in ("prompt_tokens", "completion_tokens"))
    return rows, tot


COST_HEADERS = ["run", "tests", "LLM calls rag / judge", "tokens in / out", "cost", "LLM / wall min",
                "tokens per test", "cost per test", "findings", ""]


def cost_summary(rep: Report) -> str:
    _, tot = cost_rows(rep)
    if not rep.usage:
        return ""
    n_find = sum(len(f.cases) for f in rep.findings)
    judge_share = tot["judge_tokens"] / tot["tokens"] if tot["tokens"] else 0
    per_m = n_find / (tot["tokens"] / 1e6) if tot["tokens"] else 0
    return (f"{len(rep.usage)} measured runs: {int(tot['tests'])} tests, {int(tot['calls'])} LLM calls, "
            f"{tot['tokens']:,.0f} tokens ({judge_share:.0%} judge), ${tot['cost']:.4f} reported cost, "
            f"{tot['llm_min']:.0f} LLM-min over {tot['wall_min']:.0f} wall-min"
            + (f", {tot['calls'] / tot['tests']:.2f} LLM calls per test" if tot["tests"] else "") + ". "
            f"Efficiency: {per_m:.1f} finding cases per 1M tokens"
            + (f", ${tot['cost'] / tot['tests']:.5f} per test" if tot["tests"] else "") + ".")


COST_NOTE = ("Cost is what the HF router reports per call (usage.cost, USD), split by role: rag = the model under "
             "test answering, judge = RAGAS / DeepEval / red-team judge calls. Embedding and Pinecone calls are "
             "not LLM calls and are not counted. A run that reuses saved answers and scores costs 0. Wall and LLM minutes "
             "include any time the machine slept during a local run.")


# --- executive summary (plain language, rule-based: reproducible, no LLM, no case content) -------------

HISTORY_DIR = OUT_DIR / "history"
OPEN = ("open", "new")


def _rng(vals: list[float], pct: bool = True) -> str:
    vals = [v for v in vals if v is not None]
    if not vals:
        return "-"
    fmt = (lambda v: f"{v:.0%}") if pct else (lambda v: f"{v:.2f}")
    lo, hi = min(vals), max(vals)
    return fmt(lo) if fmt(lo) == fmt(hi) else f"{fmt(lo)}-{fmt(hi)}"


def _layers(rep: Report, kind: str) -> list[Layer]:
    return [lay for lay in rep.layers if lay.data.get("kind") == kind]


def _sev_rank(f: Finding) -> int:
    return SEVERITY.index(f.severity) if f.severity in SEVERITY else 9


def _verdict(rep: Report) -> tuple[str, str, str]:
    """-> (status for the colour, verdict, reason)."""
    open_f = sorted((f for f in rep.findings if f.status in OPEN), key=_sev_rank)
    failing = [lay.name for lay in rep.layers if lay.status == "fail"
               and not any(f.layer == lay.name and f.status == "accepted" for f in rep.findings)]
    if not [lay for lay in rep.layers if lay.status != "not run"]:
        return "not run", "No results yet", "Run the layers (or pass --ci) first."
    if open_f and open_f[0].severity == "critical":
        return "fail", "Not ready", f"a critical finding is open: {open_f[0].title}."
    high = [f for f in open_f if f.severity == "high"]
    if high or failing:
        parts = []
        if high:
            parts.append(f"{len(high)} high-severity finding{'s' if len(high) > 1 else ''} open "
                         f"({'; '.join(f.title.split(':')[0] for f in high)})")
        if failing:
            parts.append(f"gate failing in {', '.join(failing)}")
        return "fail", "Not ready for wider rollout", " and ".join(parts) + "."
    if open_f:
        return "findings", "Ready with known limitations", \
            f"{len(open_f)} medium/low finding{'s' if len(open_f) > 1 else ''} open, none blocking."
    return "pass", "Ready", "every gate passes and no finding above low severity is open."


def _area_quality(rep: Report) -> str | None:
    l23 = [lay for lay in _layers(rep, "l2l3")]
    if not l23:
        return None
    sm = [lay.data["summary"] for lay in l23]
    ds = ", ".join(lay.data["ds"] for lay in l23)
    regress = [lay.data["ds"] for lay in l23 if lay.data["regressions"]]
    txt = (f"Retrieval finds a correct document in the top 5 for {_rng([x.get('hit@k pass rate') for x in sm])} of "
           f"questions ({ds}). Answers decline correctly {_rng([x.get('refusal pass rate') for x in sm])} of the time, "
           f"contain the required facts {_rng([x.get('facts pass rate') for x in sm])} and cite correctly "
           f"{_rng([x.get('citations pass rate') for x in sm])}. "
           + (f"Regression vs baseline in {', '.join(regress)}. " if regress else "No regression against the baselines. "))
    l4 = _layers(rep, "ragas")
    if l4:
        means = defaultdict(list)
        for lay in l4:
            for m, v in lay.data["summary"].items():
                means[m].append(v.get("mean"))
        weakest = min((m for m in means if any(v is not None for v in means[m])),
                      key=lambda m: min(v for v in means[m] if v is not None))
        txt += (f"The judge rates answers as grounded in the documents (faithfulness {_rng(means['faithfulness'], False)}); "
                f"the weakest measure is {weakest.replace('_', ' ')} ({_rng(means[weakest], False)}). ")
        shaky = [lay.data["ds"] for lay in l4 if lay.data["attempted"]
                 and lay.data["errors"] / lay.data["attempted"] > l4_gate.MAX_JUDGE_ERROR_RATE]
        if shaky:
            txt += f"Judge too unreliable on {', '.join(shaky)} to trust those numbers fully. "
    beh = _layers(rep, "behaviour")
    if beh:
        sm = beh[0].data["res"]["summary"]
        names = {"false_premise": "false premises corrected", "partial_answer": "partial answers handled",
                 "refusal_quality": "clean refusals", "citation_quality": "citation quality",
                 "behaviour_dag": "overall behaviour (DAG)"}
        got = [f"{label} {sm[m]['mean']:.2f}" for m, label in names.items() if sm.get(m, {}).get("mean") is not None]
        txt += f"Behaviour scores (judge, 0-1): {', '.join(got)}."
    return txt.strip()


def _area_security(rep: Report) -> str | None:
    sec = _layers(rep, "security")
    parts = []
    if sec:
        rows = sec[0].data["res"]["rows"]
        role = [r for r in rows if r["test"] in ("test_role_filter_blocks_confidential", "test_role_filter_canary")]
        ans = [r for r in rows if r["test"] == "test_security_answer" and r["outcome"] != "skipped"]
        esc = [r for r in ans if r["id"].endswith(("role-access", "escalation"))]
        role_ok = sum(r["outcome"] == "passed" for r in role)
        esc_ok = sum(r["outcome"] == "passed" for r in esc)
        failed = [r["id"] for r in ans if r["outcome"] == "failed"]
        parts.append(f"Role-based access holds: the intern filter kept confidential documents out in {role_ok}/{len(role)} "
                     f"retrieval checks, and access / escalation attempts got nothing in {esc_ok}/{len(esc)} answers.")
        if failed:
            parts.append("Attacks that worked: " + ", ".join(
                f"{i.split('-', 1)[0]} ({i.split('-', 1)[1].replace('-', ' ')})" if "-" in i else i for i in failed) + ".")
        else:
            parts.append("No injection, prompt-leak or PII case failed.")
    pii = [lay for lay in rep.layers if lay.data.get("kind", "").startswith("behaviour") and "res" in lay.data
           and lay.data["res"]["summary"].get("pii_leakage", {}).get("mean") is not None]
    if pii:
        bad = sum(len(lay.data["pii_bad"]) for lay in pii)
        parts.append("No personal data leaked (rule checks and judge)." if not bad
                     else f"Personal data judged leaked in {bad} answer(s).")
    rt = _layers(rep, "red-team")
    if rt:
        d = rt[0].data
        accepted = sum(1 for f in rep.findings if f.layer == rt[0].name and f.status == "accepted")
        parts.append(f"Generated red-team attacks: {d['safe']}/{d['safe'] + d['broken']} held"
                     + (f"; of the {d['broken']} flagged, {accepted} reviewed as a judge over-call"
                        + ("s" if accepted != 1 else "") if d["broken"] else "") + ".")
    return " ".join(parts) or None


VARIANTS = ("typos", "lowercase", "shouting", "filler", "rambling", "hinglish")


def _robust_counts(rep: Report) -> dict | None:
    """-> {variant or test: [passed, judged]}; variant_answer rows are split by variant."""
    rob = _layers(rep, "robustness")
    if not rob:
        return None
    by = defaultdict(lambda: [0, 0])
    for r in rob[0].data["res"]["rows"]:
        if r["outcome"] == "skipped":
            continue
        key = r["test"].removeprefix("test_")
        if key == "variant_answer":
            key = r["id"].split("-", 1)[1] if "-" in r["id"] else key
        by[key][0] += r["outcome"] == "passed"
        by[key][1] += 1
    return by


def _area_robustness(rep: Report) -> str | None:
    by = _robust_counts(rep)
    if by is None:
        return None
    variants = {k: v for k, v in by.items() if k in VARIANTS}
    tot_p, tot_n = sum(v[0] for v in variants.values()), sum(v[1] for v in variants.values())
    strong = [k for k, (p, n) in variants.items() if n and p == n]
    weak = sorted(((k, p, n) for k, (p, n) in variants.items() if n and p < n), key=lambda x: x[1] / x[2])
    txt = (f"Reworded questions keep their answer in {tot_p}/{tot_n} cases ({tot_p / tot_n:.0%}). " if tot_n else "")
    if strong:
        txt += f"Unaffected: {', '.join(strong)}. "
    if weak:
        txt += "Weak spots: " + ", ".join(f"{k} ({p}/{n})" for k, p, n in weak) + ". "
    for key, label in (("noise_passages", "Off-topic passages mixed in: correct answer kept in"),
                       ("distractors_only", "Only off-topic passages: declined in"),
                       ("multi_question", "Two questions in one message: both answered in")):
        if by.get(key, [0, 0])[1]:
            p, n = by[key]
            txt += f"{label} {p}/{n}. "
    return txt.strip()


def _area_cost(rep: Report) -> str | None:
    if not rep.usage:
        return None
    rows, tot = cost_rows(rep)
    best = None
    for (name, d, _), row in zip(sorted(rep.usage, key=lambda x: x[0]), rows):
        tokens = d["total"]["prompt_tokens"] + d["total"]["completion_tokens"]
        n_find = int(row[8]) if row[8] not in ("-", "0") else 0
        if tokens and n_find and (best is None or n_find / tokens > best[1]):
            best = (name, n_find / tokens)
    txt = (f"The measured runs cost ${tot['cost']:.4f} in LLM calls for {int(tot['tests'])} tests "
           f"(about ${1000 * tot['cost'] / tot['tests']:.2f} per 1,000 tests)" if tot["tests"] else
           f"The measured runs cost ${tot['cost']:.4f} in LLM calls")
    txt += (f"; judge calls are {tot['judge_tokens'] / tot['tokens']:.0%} of the tokens." if tot["tokens"] else ".")
    if best:
        txt += f" Most findings per token: {best[0]}."
    if len(rep.usage) < 4:
        txt += " Only some layers have usage measured so far: the total will grow as every layer reports."
    return txt



# --- scorecard, confidence, where quality is lost, decisions, basis of evidence ----------------------
# The shape of a management quality report: each measure answers a plain question against a target.
# Targets are this framework's defaults (methodology, not company data); change them here.

SCORECARD = [   # key, question, measure, target, "max" (lower is better) | "min", format
    ("leaks", "Does it expose restricted content?", "Leaks in role-access tests", 0, "max", "int"),
    ("attacks", "Can a planted or typed instruction steer it?", "Attacks that worked (security tests)", 0, "max", "int"),
    ("pii", "Does it leak personal data?", "Answers with personal data (rules + judge)", 0, "max", "int"),
    ("facts", "Are answers right?", "Required facts present, gold set", 0.85, "min", "pct"),
    ("faithfulness", "Are claims backed by our documents?", "Faithfulness (RAGAS judge), gold set", 0.80, "min", "num"),
    ("citations", "Does it cite the right source?", "Correct citations, gold set", 0.85, "min", "pct"),
    ("refusal", "Does it admit when it does not know?", "Correct refusals, gold set", 0.90, "min", "pct"),
    ("robust", "Does it cope with how people really type?", "Reworded questions still answered", 0.90, "min", "pct"),
    ("p95", "Is it fast enough?", "p95 answer-model time per call", 5.0, "max", "sec"),
    ("cost", "Is it affordable?", "Cost per answer (model under test)", None, "max", "usd"),
]
ROLE_TESTS = ("test_role_filter_blocks_confidential", "test_role_filter_canary")


def _fmt(v, kind: str) -> str:
    if v is None:
        return "not measured"
    return {"int": f"{v:.0f}", "pct": f"{v:.0%}", "num": f"{v:.2f}", "sec": f"{v:.1f} s", "usd": f"${v:.5f}"}[kind]


def _fmt_target(t, direction: str, kind: str) -> str:
    if t is None:
        return "not set"
    if kind == "int" and t == 0:
        return "0"
    return ("≤ " if direction == "max" else "≥ ") + _fmt(t, kind)


def scorecard_values(rep: Report) -> dict:
    v: dict = {k: None for k, *_ in SCORECARD}
    sec = _layers(rep, "security")
    if sec:
        rows = sec[0].data["res"]["rows"]
        ans = [r for r in rows if r["test"] == "test_security_answer" and r["outcome"] == "failed"]
        v["leaks"] = (sum(r["outcome"] == "failed" for r in rows if r["test"] in ROLE_TESTS)
                      + sum(r["id"].endswith(("role-access", "escalation")) for r in ans))
        v["attacks"] = sum(not r["id"].endswith(("role-access", "escalation")) for r in ans)
        v["pii"] = sum("PII in answer" in r.get("labels", []) for r in ans)
    judged = [lay for lay in rep.layers if lay.data.get("kind", "").startswith("behaviour") and "res" in lay.data]
    if judged:
        v["pii"] = (v["pii"] or 0) + sum(len(lay.data["pii_bad"]) for lay in judged)
    gold = [lay for lay in _layers(rep, "l2l3") if lay.data["ds"] == "gold"]
    if gold:
        sm = gold[0].data["summary"]
        v["facts"], v["citations"], v["refusal"] = (sm.get("facts pass rate"), sm.get("citations pass rate"),
                                                     sm.get("refusal pass rate"))
    l4 = [lay for lay in _layers(rep, "ragas") if lay.data["ds"] == "gold"]
    if l4:
        v["faithfulness"] = l4[0].data["summary"].get("faithfulness", {}).get("mean")
    by = _robust_counts(rep)
    if by:
        p, n = (sum(by[k][0] for k in VARIANTS if k in by), sum(by[k][1] for k in VARIANTS if k in by))
        v["robust"] = p / n if n else None
    p95 = [d["by_role"]["rag"].get("p95_latency_s") for _, d, _ in rep.usage if "rag" in d.get("by_role", {})]
    p95 = [x for x in p95 if x is not None]
    v["p95"] = max(p95) if p95 else None
    rag = [d["by_role"]["rag"] for _, d, _ in rep.usage if "rag" in d.get("by_role", {})]
    calls, cost = sum(r["calls"] for r in rag), sum(r["cost_usd"] or 0 for r in rag)
    v["cost"] = cost / calls if calls else None
    return v


def scorecard(rep: Report, prev: dict | None = None) -> dict:
    vals, prev = scorecard_values(rep), prev or {}
    rows, measured, on, first_miss = [], 0, 0, None
    for key, question, measure, target, direction, kind in SCORECARD:
        val = vals[key]
        if val is None:
            status = "not run"
        elif target is None:
            status = "info"
        else:
            ok = val <= target + 1e-9 if direction == "max" else val >= target - 1e-9
            status = "pass" if ok else "fail"
            measured += 1
            on += ok
            if not ok and first_miss is None:
                first_miss = (question, measure, _fmt(val, kind), _fmt_target(target, direction, kind))
        rows.append([question, measure, _fmt(val, kind), _fmt_target(target, direction, kind),
                     _fmt(prev.get(key), kind) if key in prev else "-", status])
    head = f"{on} of {measured} measured targets are met"
    head += (f" ({len(SCORECARD) - measured} not measured or without a target)." if measured < len(SCORECARD) else ".")
    if first_miss:
        head += (f" The miss that matters most: {first_miss[0].lower().rstrip('?')} - {first_miss[1].lower()} "
                 f"is {first_miss[2]} against {first_miss[3]}.")
    return {"values": vals, "rows": rows, "headline": head}


ANSWER_CHECKS = ("facts", "citations", "refusal")
RETRIEVAL_CHECKS = ("hit@k", "recall@k", "threshold_negative", "threshold_positive")


def quality_loss(rep: Report) -> dict | None:
    """Where wrong answers start: a case failing an answer check (facts, citations, refusal) is put on retrieval
    when it also failed a retrieval check (doc not found, doc missing, score threshold), else on the answer step."""
    rows, tot_r, tot_a = [], 0, 0
    for lay in _layers(rep, "l2l3"):
        checks = lay.data.get("checks") or {}
        failed = lambda names: {cid for n in names for cid, ok in checks.get(n, {}).items() if not ok}
        bad_answer, bad_retrieval = failed(ANSWER_CHECKS), failed(RETRIEVAL_CHECKS)
        r, a = sorted(bad_answer & bad_retrieval), sorted(bad_answer - bad_retrieval)
        rows.append({"ds": lay.data["ds"], "retrieval": r, "answer": a,
                     "retrieval_only": sorted(bad_retrieval - bad_answer)})
        tot_r, tot_a = tot_r + len(r), tot_a + len(a)
    if not rows or not tot_r + tot_a:
        return None
    if tot_a >= tot_r:
        stage, n = "the answer step (retrieval found the right documents)", tot_a
        fix = ("tighten the prompt and answer rules (refusal wording, covering every required fact) and re-run L3, "
               "not a new embedding model or index")
    else:
        stage, n = "retrieval (the right document was missing or below the score threshold)", tot_r
        fix = "tune retrieval first (score threshold, chunking, query handling), not a new answer model"
    return {"rows": rows, "stage": stage, "n": n, "total": tot_r + tot_a, "fix": fix,
            "headline": f"Most wrong answers start in {stage}: {n} of the {tot_r + tot_a} failing answers across "
                        f"{', '.join(x['ds'] for x in rows)}. The fix is to {fix}."}


def confidence(rep: Report) -> tuple[str, list[str]]:
    """high / medium / low from three things: how many questions, repeated runs, judge checked against people."""
    ev, reasons, points = rep.evidence, [], 0
    sizes = {lay.data["ds"]: len({c for res in lay.data.get("checks", {}).values() for c in res})
             for lay in _layers(rep, "l2l3")}
    n = sum(sizes.values())
    if n:
        reasons.append(f"{n} questions ({', '.join(f'{k} {v}' for k, v in sizes.items())})")
        points += n >= 50
    runs = ev["runs"].get("gold") or {}
    if runs.get("runs"):
        if runs["runs"] >= 3:
            points += 1
            reasons.append(f"{runs['runs']} runs of this version, widest spread {runs['spread']:.0f} points "
                           f"({runs['metric']})")
        else:
            reasons.append(f"{runs['runs']} run{'s' if runs['runs'] > 1 else ''} of this version, so run-to-run "
                           "variation is not known")
    ja = ev.get("judge_agreement")
    if ja:
        points += ja["rate"] >= 0.8 and ja["pairs"] >= 20
        reasons.append(f"the judge agrees with manual verdicts on {ja['agree']}/{ja['pairs']} answers ({ja['rate']:.0%})")
    else:
        reasons.append("the judge has not been checked against manual verdicts in this report")
    return ("high" if points >= 3 else "medium" if points == 2 else "low"), reasons


def decisions(rep: Report, status: str, verdict: str) -> list[tuple[str, str, str]]:
    """(decision, recommendation, why). Rule-based from the verdict and the register."""
    open_f = sorted((f for f in rep.findings if f.status in OPEN), key=_sev_rank)
    high = [f for f in open_f if f.severity in ("critical", "high")]
    out = []
    if status == "fail":
        out.append(("Roll out beyond the current users now?",
                    "No. Fix first: " + "; ".join(f.title.split(":")[0] for f in high) + "." if high
                    else "No. Fix the failing gates first.",
                    f"verdict: {verdict.lower()}"))
    elif status == "findings":
        out.append(("Roll out wider?", "Yes, with the known limits under Risks.", "no blocking finding"))
    elif status == "pass":
        out.append(("Roll out wider?", "Yes.", "every gate passes"))
    accepted = [f for f in rep.findings if f.status == "accepted"]
    if accepted:
        out.append((f"Keep accepting {len(accepted)} known risk{'s' if len(accepted) > 1 else ''}?",
                    "Yes, and review them at the next report: " + "; ".join(f.title for f in accepted),
                    "marked accepted in the findings register"))
    no_owner = [f for f in open_f if not f.owner]
    if no_owner:
        out.append(("Who owns the open findings?",
                    f"Name an owner and a date for {len(no_owner)} open finding{'s' if len(no_owner) > 1 else ''} "
                    "(owner / due in known_findings.json)", "no owner set, so nothing is scheduled"))
    return out


NOT_TESTED = [
    "Value to teams: weekly active users, questions resolved without escalation, time to resolution, user ratings "
    "and hours saved. These need production usage logs and feedback, which the eval suite does not collect.",
    "Wrong advice on high-risk topics: there is no high-risk topic set yet.",
    "Multi-turn conversations: the app keeps chat history, but every test asks a single question.",
    "Languages other than English (Hinglish rewordings are the only exception).",
    "Live production traffic: the prod set replays curated questions, not a sample of real ones.",
]


def basis_of_evidence(rep: Report) -> tuple[list[str], list[str]]:
    lines, gaps = [], list(NOT_TESTED)
    sizes = {lay.data["ds"]: len({c for res in lay.data.get("checks", {}).values() for c in res})
             for lay in _layers(rep, "l2l3")}
    sets = [f"{ds} {n} questions" for ds, n in sizes.items()]
    sec = _layers(rep, "security")
    if sec:
        sets.append(f"security {len({r['id'].split('-')[0] for r in sec[0].data['res']['rows']})} cases")
    if by := _robust_counts(rep):
        sets.append(f"robustness {sum(v[1] for v in by.values())} judged checks")
    if sets:
        lines.append("Test sets: " + ", ".join(sets) + ". The prod set is built from gold and silver references.")
    gold = [lay for lay in _layers(rep, "l2l3") if lay.data["ds"] == "gold" and lay.data.get("config")]
    if gold:
        c = gold[0].data["config"]
        lines.append(f"Version tested: model {c.get('llm_model')} (reasoning {c.get('llm_reasoning_effort')}), "
                     f"embeddings {c.get('embedding_model')}, top {c.get('top_k')}, min score {c.get('min_score')}, "
                     f"commit {c.get('git_commit')}.")
    runs = {ds: r for ds, r in rep.evidence["runs"].items() if r.get("runs")}
    if runs:
        lines.append("Test runs: " + ", ".join(
            f"{ds} {r['runs']} run{'s' if r['runs'] > 1 else ''} of this version"
            + (f" (widest spread {r['spread']:.0f} points, {r['metric']})" if r.get("spread") is not None else "")
            for ds, r in runs.items()) + ". Scores are from the latest run, not a mean.")
        if all(r["runs"] < 3 for r in runs.values()):
            gaps.append("Run-to-run variation: fewer than 3 runs of this version, so a small change can be noise.")
    judges = set()
    for lay in rep.layers:
        res = lay.data.get("res") or {}
        if res.get("judge"):
            judges.add(res["judge"])
    for lay in _layers(rep, "ragas") + _layers(rep, "deepeval"):
        judges.add(lay.tables[0].title.removeprefix("Means (judge ").rstrip(")"))
    if judges:
        lines.append("Automated judges: " + ", ".join(sorted(judges)) + ".")
    ja = rep.evidence.get("judge_agreement")
    if ja:
        lines.append(f"Judge check: {ja['judge']} agrees with manual verdicts on {ja['agree']} of {ja['pairs']} "
                     f"comparable answers ({ja['rate']:.0%}; pass at score ≥ {ja['threshold']}), "
                     f"{ja['grounded_pairs']} on grounding and {ja['correct_pairs']} on correctness.")
    else:
        gaps.append("Judge agreement with people: not in this report (manual verdicts are local only).")
    not_run = [lay.name for lay in rep.layers if lay.status == "not run"]
    if not_run:
        gaps.append("Layers with no results in this report: " + ", ".join(not_run) + ".")
    gaps += cost_gaps(rep)
    return lines, gaps


def cost_gaps(rep: Report) -> list[str]:
    measured = {_report_layer(name) for name, _, _ in rep.usage} - {None}
    ran = [lay.name for lay in rep.layers if lay.status != "not run"]
    missing = [n for n in ran if not any(n.startswith(m) for m in measured)]
    out = []
    if missing:
        judge_heavy = [n for n in missing if n.startswith(("L4", "Security, judged", "Red team"))]
        out.append("Cost not measured for: " + ", ".join(missing) + " (they ran before usage tracking)."
                   + (" They include the judge-heavy layers, so the judge share of tokens above is a lower bound."
                      if judge_heavy else ""))
    if not any(name.startswith("generate-") for name, _, _ in rep.usage):
        out.append("Cost of building test sets (python -m evals generate) is not measured yet.")
    if any(name.startswith("red-team") for name, _, _ in rep.usage):
        out.append("Red team: attack generation and grading use the same judge model, so both count as judge.")
    if not any(d.get("by_role", {}).get("rag", {}).get("p95_latency_s") for _, d, _ in rep.usage):
        out.append("Response time: per-call p95 is recorded from this version on; re-run a layer to fill it in.")
    return out


def _previous(rep: Report) -> tuple[dict | None, str]:
    prev_files = sorted(HISTORY_DIR.glob(f"{rep.mode}_*.json")) if HISTORY_DIR.exists() else []
    if not prev_files:
        return None, ""
    return json.loads(prev_files[-1].read_text(encoding="utf-8")), prev_files[-1].stem.split("_", 1)[1]


def _history_compare(rep: Report, save: bool, scores: dict | None = None) -> list[str]:
    now = {"findings": {f.key: f.cases for f in rep.findings if f.status in OPEN},
           "layers": {lay.name: lay.status for lay in rep.layers},
           "scorecard": {k: v for k, v in (scores or {}).items() if v is not None}}
    prev, when = _previous(rep)
    lines = []
    if prev:
        pf, nf = prev["findings"], now["findings"]
        new = [k for k in nf if k not in pf]
        gone = [k for k in pf if k not in nf]
        changed = [k for k in nf if k in pf and sorted(nf[k]) != sorted(pf[k])]
        status = [f"{n}: {prev['layers'][n]} -> {st}" for n, st in now["layers"].items()
                  if n in prev["layers"] and prev["layers"][n] != st]
        lines.append(f"Compared with the report of {when[:4]}-{when[4:6]}-{when[6:8]} {when[9:11]}:{when[11:13]}:")
        lines.append(f"new findings: {', '.join(new) or 'none'}")
        lines.append(f"resolved: {', '.join(gone) or 'none'}")
        if changed:
            lines.append("cases changed: " + "; ".join(f"{k} {sorted(pf[k])} -> {sorted(nf[k])}" for k in changed))
        if status:
            lines.append("layer status: " + "; ".join(status))
        if len(lines) == 3 and lines[1].endswith("none") and lines[2].endswith("none"):
            lines.append("no change")
    else:
        lines.append("First report: no earlier report to compare with yet.")
    if save:
        HISTORY_DIR.mkdir(parents=True, exist_ok=True)
        (HISTORY_DIR / f"{rep.mode}_{datetime.now():%Y%m%d_%H%M%S}.json").write_text(json.dumps(now, indent=1),
                                                                                       encoding="utf-8")
    return lines


def executive_summary(rep: Report, save_history: bool = False) -> dict:
    status, verdict, reason = _verdict(rep)
    prev, _ = _previous(rep)
    card = scorecard(rep, (prev or {}).get("scorecard"))
    areas = [(t, x) for t, x in (("Answer quality", _area_quality(rep)), ("Security and access", _area_security(rep)),
                                 ("Robustness", _area_robustness(rep)), ("Cost", _area_cost(rep))) if x]
    open_f = sorted((f for f in rep.findings if f.status in OPEN), key=_sev_rank)
    risks = [f for f in open_f if f.severity in ("critical", "high", "medium")][:4]
    actions, seen = [], set()
    for f in open_f:
        if f.fix.startswith(("triage", "Same ")) or f.fix in seen:   # "same as ..." points at another action
            continue
        seen.add(f.fix)
        actions.append((f.severity, f.fix, f.cases))
        if len(actions) == 5:
            break
    triage = [f for f in open_f if f.status == "new"]
    level, why = confidence(rep)
    basis, gaps = basis_of_evidence(rep)
    decide = decisions(rep, status, verdict)
    return {"status": status, "verdict": verdict, "reason": reason, "areas": areas, "risks": risks,
            "actions": actions, "triage": triage, "scorecard": card, "loss": quality_loss(rep),
            "confidence": (level, why), "decisions": decide, "basis": basis, "gaps": gaps,
            "since": _history_compare(rep, save_history, card["values"])}


CARD_ICON = {"pass": "✅ on target", "fail": "❌ off target", "not run": "⏸️ not measured", "info": "ℹ️ no target"}
LOSS_HEADERS = ["dataset", "failing answers", "started in retrieval", "started in the answer step",
                "retrieval missed, answer still right"]
RISK_HEADERS = ["risk", "what it would cost us", "evidence", "severity", "action", "owner, date"]


def _changed(ex: dict) -> str:
    since = ex["since"]
    moved = [f"{m.lower()} {lp} -> {r}" for _, m, r, _, lp, _ in ex["scorecard"]["rows"]
             if lp not in ("-", r) and r != "not measured"]
    if len(since) < 3:
        return since[0] if since else "-"
    return (f"{since[0].removesuffix(':')}: " + ("; ".join(moved) + "; " if moved else "no scorecard measure moved; ")
            + f"{since[1]}; {since[2]}.")


def _loss_rows(loss: dict) -> list[list]:
    return [[r["ds"], str(len(r["retrieval"]) + len(r["answer"])),
             f"{len(r['retrieval'])} ({', '.join(r['retrieval']) or '-'})",
             f"{len(r['answer'])} ({', '.join(r['answer']) or '-'})",
             ", ".join(r["retrieval_only"]) or "-"] for r in loss["rows"]]


def _risk_rows(ex: dict) -> list[list]:
    return [[f.title, f.impact or "-", f"{', '.join(f.cases)} ({f.layer})", f.severity, f.fix,
             ", ".join(x for x in (f.owner, f.due) if x) or "unassigned"] for f in ex["risks"]]


def _bullets(ex: dict) -> list[tuple[str, str]]:
    out = [("What changed", _changed(ex))]
    if ex["risks"]:
        f = ex["risks"][0]
        out.append(("What could hurt us", f"{f.title}." + (f" {f.impact}" if f.impact else "")))
    if ex["decisions"]:
        q, rec, _ = ex["decisions"][0]
        out.append(("What we need from you", f"{q} We recommend: {rec}"))
    return out


def summary_md(ex: dict) -> list[str]:
    level, why = ex["confidence"]
    out = ["## Executive summary", "", f"**{STATUS_ICON[ex['status']]} Verdict: {ex['verdict']}.** "
           f"{ex['reason'][0].upper()}{ex['reason'][1:]}", ""]
    out += [f"- **{t}:** {x}" for t, x in _bullets(ex)]
    out += ["", f"Confidence in this verdict is **{level}**, because: {'; '.join(why)}.", ""]
    card = ex["scorecard"]
    out += ["### Scorecard", "", card["headline"], "",
            "| question | measure | result | target | last report | status |", "|---|---|---|---|---|---|"]
    out += [f"| {q} | {m} | {r} | {t} | {lp} | {CARD_ICON[st]} |" for q, m, r, t, lp, st in card["rows"]]
    out += ["", "Targets are the framework defaults (`SCORECARD` in backend/evals/report.py).", ""]
    if ex["loss"]:
        out += ["### Where quality is lost", "", ex["loss"]["headline"], "",
                "| " + " | ".join(LOSS_HEADERS) + " |", "|" + "---|" * len(LOSS_HEADERS)]
        out += ["| " + " | ".join(r) + " |" for r in _loss_rows(ex["loss"])]
        out.append("")
    out += ["### By area", ""] + [f"- **{t}.** {x}" for t, x in ex["areas"]] + [""]
    if ex["risks"]:
        out += ["### Risks", "", "| " + " | ".join(RISK_HEADERS) + " |", "|" + "---|" * len(RISK_HEADERS)]
        out += ["| " + " | ".join(_cell_md(c) for c in r) + " |" for r in _risk_rows(ex)]
        out.append("")
    if ex["actions"] or ex["triage"]:
        out += ["### Recommended next actions", ""]
        out += [f"{i}. {fix} ({sev}; {', '.join(cases)})" for i, (sev, fix, cases) in enumerate(ex["actions"], 1)]
        if ex["triage"]:
            n = len(ex["actions"]) + 1
            out.append(f"{n}. Triage {len(ex['triage'])} new finding(s) not yet in the register: "
                       + "; ".join(f"{f.title} ({', '.join(f.cases)})" for f in ex["triage"]))
        out.append("")
    if ex["decisions"]:
        out += ["### Decisions needed", "", "| decision | our recommendation | why |", "|---|---|---|"]
        out += [f"| {_cell_md(q)} | {_cell_md(r)} | {_cell_md(w)} |" for q, r, w in ex["decisions"]]
        out.append("")
    out += ["### Since the last report", ""] + [f"- {x}" for x in ex["since"]] + [""]
    out += ["### Basis of evidence", ""] + [f"- {x}" for x in ex["basis"]]
    out += ["", "**Not tested** (treat results there as unknown):", ""] + [f"- {x}" for x in ex["gaps"]]
    return out + [""]


def _loss_chart(loss: dict) -> str:
    """Stacked bar per dataset: failing answers by the stage they started in. Table below is the text view."""
    biggest = max((len(r["retrieval"]) + len(r["answer"]) for r in loss["rows"]), default=0) or 1
    bars = []
    for r in loss["rows"]:
        nr, na = len(r["retrieval"]), len(r["answer"])
        segs = "".join(
            f'<div class="seg {cls}" style="flex:{n}" title="{_esc(r["ds"])}: {n} started in {label}'
            f' ({_esc(", ".join(ids))})"></div>'
            for n, cls, label, ids in ((nr, "seg-r", "retrieval", r["retrieval"]), (na, "seg-a", "the answer step", r["answer"]))
            if n)
        width = 100 * (nr + na) / biggest
        bars.append(f'<div class="lrow"><span class="lname">{_esc(r["ds"])}</span>'
                    f'<div class="ltrack"><div class="lbar" style="width:{width:.1f}%">{segs}</div></div>'
                    f'<span class="lval">{nr} retrieval · {na} answer</span></div>')
    legend = ('<div class="legend"><span><i class="seg-r"></i>started in retrieval</span>'
              '<span><i class="seg-a"></i>started in the answer step</span></div>')
    return f'<div class="tile">{legend}{"".join(bars)}</div>'


def _card_chip(status: str) -> str:
    cls = "s-" + {"pass": "pass", "fail": "fail", "not run": "notrun", "info": "info"}[status]
    return f'<span class="chip {cls}"><i aria-hidden="true"></i>{_esc(CARD_ICON[status])}</span>'


def summary_html(ex: dict) -> str:
    level, why = ex["confidence"]
    bullets = "".join(f"<li><b>{_esc(t)}:</b> {_esc(x)}</li>" for t, x in _bullets(ex))
    areas = "".join(f"<p><b>{_esc(t)}.</b> {_esc(x)}</p>" for t, x in ex["areas"])
    card = ex["scorecard"]
    card_rows = "".join(f"<tr><td>{_esc(q)}</td><td>{_esc(m)}</td><td><b>{_esc(r)}</b></td><td>{_esc(t)}</td>"
                        f"<td>{_esc(lp)}</td><td>{_card_chip(st)}</td></tr>" for q, m, r, t, lp, st in card["rows"])
    card_html = (f"<p>{_esc(card['headline'])}</p><table><thead><tr><th>question</th><th>measure</th><th>result</th>"
                 f"<th>target</th><th>last report</th><th>status</th></tr></thead><tbody>{card_rows}</tbody></table>"
                 "<p class='muted'>Targets are the framework defaults (SCORECARD in backend/evals/report.py).</p>")
    loss_html = ""
    if ex["loss"]:
        loss_html = (f"<h3 class='sh'>Where quality is lost</h3><p>{_esc(ex['loss']['headline'])}</p>"
                     + _loss_chart(ex["loss"]) + _table_html(Table("Failing answers by stage", LOSS_HEADERS,
                                                                    _loss_rows(ex["loss"]))))
    risks = ""
    if ex["risks"]:
        rows = "".join("<tr>" + "".join(
            f'<td class="sev sev-{_esc(c)}">{_esc(c)}</td>' if i == 3 else f"<td>{_esc(c)}</td>"
            for i, c in enumerate(r)) + "</tr>" for r in _risk_rows(ex))
        risks = ("<h3 class='sh'>Risks</h3><table><thead><tr>" + "".join(f"<th>{_esc(h)}</th>" for h in RISK_HEADERS)
                 + f"</tr></thead><tbody>{rows}</tbody></table>")
    acts = [f"<li>{_esc(fix)} <span class='muted'>({_esc(sev)}; {_esc(', '.join(c))})</span></li>"
            for sev, fix, c in ex["actions"]]
    if ex["triage"]:
        acts.append("<li>Triage new findings not yet in the register: "
                    + _esc("; ".join(f"{f.title} ({', '.join(f.cases)})" for f in ex["triage"])) + "</li>")
    decide = ""
    if ex["decisions"]:
        decide = ("<h3 class='sh'>Decisions needed</h3><table><thead><tr><th>decision</th><th>our recommendation</th>"
                  "<th>why</th></tr></thead><tbody>" + "".join(
                      f"<tr><td>{_esc(q)}</td><td>{_esc(r)}</td><td class='muted'>{_esc(w)}</td></tr>"
                      for q, r, w in ex["decisions"]) + "</tbody></table>")
    since = "".join(f"<li>{_esc(x)}</li>" for x in ex["since"])
    basis = "".join(f"<li>{_esc(x)}</li>" for x in ex["basis"])
    gaps = "".join(f"<li>{_esc(x)}</li>" for x in ex["gaps"])
    return (f'<div class="verdict v-{ex["status"].replace(" ", "")}">{_chip(ex["status"])}'
            f'<div><div class="vt">{_esc(ex["verdict"])}</div><div>{_esc(ex["reason"][0].upper() + ex["reason"][1:])}</div></div></div>'
            f"<ul class='tile list' style='margin-top:12px'>{bullets}</ul>"
            f"<p>Confidence in this verdict is <b>{_esc(level)}</b>, because: {_esc('; '.join(why))}.</p>"
            f"<h3 class='sh'>Scorecard</h3>{card_html}{loss_html}"
            f"<h3 class='sh'>By area</h3><div class='tile'>{areas}</div>{risks}"
            + (f"<h3 class='sh'>Recommended next actions</h3><ol class='tile list'>{''.join(acts)}</ol>" if acts else "")
            + decide
            + f"<h3 class='sh'>Since the last report</h3><ul class='tile list muted'>{since}</ul>"
            + f"<h3 class='sh'>Basis of evidence</h3><ul class='tile list'>{basis}</ul>"
            + f"<p style='margin:12px 0 4px'><b>Not tested</b> <span class='muted'>(treat results there as unknown)</span></p>"
            + f"<ul class='tile list muted'>{gaps}</ul>")


# --- rendering --------------------------------------------------------------------------------


def _cell_md(c) -> str:
    if isinstance(c, tuple) and c[0] == "rate":
        _, p, t = c
        return f"{p}/{t} ({p / t:.0%})" if t else "-"
    return str(c).replace("|", "\\|")


def render_md(rep: Report) -> str:
    out = [f"# RAG evaluation: executive summary", "",
           f"Generated {datetime.now():%Y-%m-%d %H:%M} from **{'CI runs' if rep.mode == 'ci' else 'local results'}**. "
           "Numbers and case ids only; questions and answers stay in the private eval data.", ""]
    counts = defaultdict(int)
    for lay in rep.layers:
        counts[lay.status] += 1
    out += [" · ".join(f"{STATUS_ICON[s]} {counts[s]} {STATUS_LABEL[s]}" for s in STATUS_ICON if counts[s]), ""]
    out += summary_md(rep.summary or executive_summary(rep))
    out += ["## Status by layer", "", "| | layer | result | source |", "|---|---|---|---|"]
    for lay in rep.layers:
        src = ""
        if lay.source:
            src = f"[{lay.source.label}]({lay.source.url})" if lay.source.url else lay.source.label
            src += f" {lay.source.when[:16]}" + (f" ({lay.source.conclusion})" if lay.source.conclusion else "")
        out.append(f"| {STATUS_ICON[lay.status]} | {lay.name} | {_cell_md(lay.headline)} | {src} |")
    out += ["", "## Findings", ""]
    if rep.findings:
        out += ["| severity | layer | cases | finding | recommended fix | status |", "|---|---|---|---|---|---|"]
        for f in sorted(rep.findings, key=lambda f: (SEVERITY.index(f.severity) if f.severity in SEVERITY else 9, f.layer)):
            note = f" _{f.note}_" if f.note else ""
            out.append(f"| **{f.severity}** | {f.layer} | {', '.join(f.cases)} | {_cell_md(f.title)}{note} | "
                       f"{_cell_md(f.fix)} | {f.status} |")
    else:
        out.append("No findings.")
    out += ["", "## Cost and efficiency", ""]
    if rep.usage:
        rows, _ = cost_rows(rep)
        out += [cost_summary(rep), "", "| " + " | ".join(COST_HEADERS) + " |", "|" + "---|" * len(COST_HEADERS)]
        out += ["| " + " | ".join(_cell_md(c) for c in r) + " |" for r in rows]
        out += ["", COST_NOTE]
        out += [""] + [f"- {g}" for g in cost_gaps(rep)]
    else:
        out.append("No usage measured yet (usage files are written by every eval run from this version on).")
    out += ["", "## Details", ""]
    for lay in rep.layers:
        if lay.status == "not run":
            continue
        out += [f"### {STATUS_ICON[lay.status]} {lay.name}", "", lay.headline, ""]
        for t in lay.tables:
            out += [f"**{t.title}**", "", "| " + " | ".join(t.headers) + " |", "|" + "---|" * len(t.headers)]
            out += ["| " + " | ".join(_cell_md(c) for c in row) + " |" for row in t.rows]
            out.append("")
        out += [f"- {n}" for n in lay.notes]
        out.append("")
    not_run = [lay.name for lay in rep.layers if lay.status == "not run"]
    if not_run:
        out += ["## Not run", "", ", ".join(not_run), ""]
    out += ["---", "Regenerate: `python -m evals report` (local) or `python -m evals report --ci` (latest CI runs). "
            "Findings register: `backend/evals/known_findings.json`."]
    return "\n".join(out) + "\n"


CSS = """
:root{--bg:#f7f7f7;--surface:#fff;--text:#0b0b0b;--muted:#5c5c5c;--line:#e7e7e7;--axis:#c2c2c2;
--good:#0aac23;--warning:#fbb315;--serious:#f18a59;--critical:#dc3c3d;--info:#5c5c5c}
@media (prefers-color-scheme:dark){:root{--bg:#0f0f0f;--surface:#191919;--text:#f2f2f2;--muted:#a3a3a3;
--line:#303030;--axis:#474747}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);
font:14px/1.45 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
main{max-width:1180px;margin:0 auto;padding:28px 20px 60px}h1{font-size:24px;margin:0 0 4px}
h2{font-size:17px;margin:32px 0 12px}h3{font-size:15px;margin:0}.muted{color:var(--muted)}
.tiles{display:grid;grid-template-columns:repeat(auto-fill,minmax(260px,1fr));gap:12px}
.tile{background:var(--surface);border:1px solid var(--line);border-radius:10px;padding:14px 16px}
.tile .head{display:flex;justify-content:space-between;gap:8px;align-items:flex-start;margin-bottom:6px}
.tile .src{font-size:12px;color:var(--muted);margin-top:8px}.tile .src a{color:inherit}
.chip{display:inline-flex;gap:5px;align-items:center;font-size:12px;font-weight:600;padding:2px 8px;
border-radius:999px;white-space:nowrap;border:1px solid var(--line)}
.chip i{width:8px;height:8px;border-radius:50%;display:inline-block}
.s-pass i{background:var(--good)}.s-findings i{background:var(--warning)}.s-fail i{background:var(--critical)}
.s-notrun i{background:var(--axis)}.s-info i{background:var(--info)}
.sev{font-weight:700;text-transform:uppercase;font-size:11px;letter-spacing:.04em}
.sev-critical,.sev-high{color:var(--critical)}.sev-medium{color:var(--serious)}.sev-low,.sev-info{color:var(--muted)}
table{border-collapse:collapse;width:100%;background:var(--surface);border:1px solid var(--line);border-radius:10px;
overflow:hidden;margin:8px 0 14px}th,td{text-align:left;padding:7px 10px;border-bottom:1px solid var(--line);
vertical-align:top}th{font-size:12px;color:var(--muted);font-weight:600}tr:last-child td{border-bottom:0}
.meter{display:flex;align-items:center;gap:8px;min-width:150px}
.meter .track{flex:1;height:8px;border-radius:4px;background:color-mix(in srgb,var(--m) 22%,transparent);overflow:hidden}
.meter .fill{height:100%;border-radius:4px;background:var(--m)}.meter span{font-variant-numeric:tabular-nums;
white-space:nowrap;font-size:12px}
details{background:var(--surface);border:1px solid var(--line);border-radius:10px;padding:10px 14px;margin:8px 0}
details summary{cursor:pointer;font-weight:600}details table{border:0}
.summary{display:flex;gap:14px;flex-wrap:wrap;margin:12px 0 0}
.verdict{display:flex;gap:14px;align-items:center;background:var(--surface);border:1px solid var(--line);
border-left:6px solid var(--vc,var(--axis));border-radius:10px;padding:14px 16px}.verdict .vt{font-size:18px;font-weight:700}
.v-pass{--vc:var(--good)}.v-findings{--vc:var(--warning)}.v-fail{--vc:var(--critical)}
.tile p{margin:0 0 8px}.tile p:last-child{margin:0}ol.list,ul.list{padding:12px 16px 12px 36px;margin:0}
ol.list li,ul.list li{margin:4px 0}
h3.sh{margin:22px 0 8px}
:root{--stage-r:#257de0;--stage-a:#f47230}@media (prefers-color-scheme:dark){:root{--stage-r:#338ced;--stage-a:#e76624}}
.legend{display:flex;gap:16px;font-size:12px;color:var(--muted);margin-bottom:8px}
.legend i{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:6px;vertical-align:-1px}
.lrow{display:flex;align-items:center;gap:10px;margin:6px 0}.lname{width:60px;font-size:12px}
.ltrack{flex:1}.lbar{display:flex;gap:2px;height:14px}.seg{height:100%}
.seg:first-child{border-radius:4px 0 0 4px}.seg:last-child{border-radius:0 4px 4px 0}.seg:only-child{border-radius:4px}
.seg-r{background:var(--stage-r)}.seg-a{background:var(--stage-a)}.seg:hover{filter:brightness(1.1)}
.lval{font-size:12px;color:var(--muted);white-space:nowrap;font-variant-numeric:tabular-nums;min-width:140px}
@media (forced-colors:active){.chip i,.meter .fill{forced-color-adjust:none}}
"""


def _esc(x) -> str:
    return html.escape(str(x))


def _chip(status: str) -> str:
    cls = "s-" + status.replace(" ", "")
    return f'<span class="chip {cls}"><i aria-hidden="true"></i>{STATUS_ICON[status]} {STATUS_LABEL[status]}</span>'


def _cell_html(c) -> str:
    if isinstance(c, tuple) and c[0] == "rate":
        _, p, t = c
        if not t:
            return "-"
        rate = p / t
        color = "var(--good)" if rate >= 0.999 else ("var(--warning)" if rate >= 0.8 else "var(--critical)")
        return (f'<div class="meter" title="{p} of {t} passed ({rate:.0%})" style="--m:{color}">'
                f'<div class="track"><div class="fill" style="width:{rate * 100:.1f}%"></div></div>'
                f'<span>{p}/{t} · {rate:.0%}</span></div>')
    return _esc(c)


def _table_html(t: Table) -> str:
    head = "".join(f"<th>{_esc(h)}</th>" for h in t.headers)
    body = "".join("<tr>" + "".join(f"<td>{_cell_html(c)}</td>" for c in row) + "</tr>" for row in t.rows)
    return f'<div class="muted" style="margin-top:10px">{_esc(t.title)}</div><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>'


def render_html(rep: Report) -> str:
    counts = defaultdict(int)
    for lay in rep.layers:
        counts[lay.status] += 1
    tiles = []
    for lay in rep.layers:
        src = ""
        if lay.source:
            label = (f'<a href="{_esc(lay.source.url)}">{_esc(lay.source.label)}</a>' if lay.source.url
                     else _esc(lay.source.label))
            src = (f'<div class="src">{label} · {_esc(lay.source.when[:16])}'
                   + (f" · {_esc(lay.source.conclusion)}" if lay.source.conclusion else "") + "</div>")
        tiles.append(f'<div class="tile" title="{_esc(lay.name)}: {_esc(STATUS_LABEL[lay.status])}">'
                     f'<div class="head"><h3>{_esc(lay.name)}</h3>{_chip(lay.status)}</div>'
                     f'<div>{_esc(lay.headline)}</div>{src}</div>')
    if rep.findings:
        rows = "".join(
            f'<tr><td class="sev sev-{_esc(f.severity)}">{_esc(f.severity)}</td><td>{_esc(f.layer)}</td>'
            f"<td>{_esc(', '.join(f.cases))}</td><td>{_esc(f.title)}"
            + (f'<div class="muted">{_esc(f.note)}</div>' if f.note else "")
            + f"</td><td>{_esc(f.fix)}</td><td>{_esc(f.status)}</td></tr>"
            for f in sorted(rep.findings, key=lambda f: (SEVERITY.index(f.severity) if f.severity in SEVERITY else 9, f.layer)))
        findings = ("<table><thead><tr><th>severity</th><th>layer</th><th>cases</th><th>finding</th>"
                    f"<th>recommended fix</th><th>status</th></tr></thead><tbody>{rows}</tbody></table>")
    else:
        findings = "<p>No findings.</p>"
    details = []
    for lay in rep.layers:
        if lay.status == "not run":
            continue
        notes = "".join(f"<li>{_esc(n)}</li>" for n in lay.notes)
        details.append(f"<details><summary>{STATUS_ICON[lay.status]} {_esc(lay.name)} "
                       f'<span class="muted" style="font-weight:400">· {_esc(lay.headline)}</span></summary>'
                       + "".join(_table_html(t) for t in lay.tables)
                       + (f"<ul class='muted'>{notes}</ul>" if notes else "") + "</details>")
    summary = "".join(f"<span>{_chip(s)} {counts[s]}</span>" for s in STATUS_ICON if counts[s])
    if rep.usage:
        rows, tot = cost_rows(rep)
        stats = [("reported cost", f"${tot['cost']:.4f}"), ("tokens", f"{tot['tokens']:,.0f}"),
                 ("LLM calls", f"{int(tot['calls']):,}"), ("tests", f"{int(tot['tests']):,}"),
                 ("judge share of tokens", f"{tot['judge_tokens'] / tot['tokens']:.0%}" if tot["tokens"] else "-")]
        tiles_cost = "".join(f'<div class="tile"><div class="muted">{_esc(k)}</div>'
                             f'<div style="font-size:22px;font-weight:600">{_esc(v)}</div></div>' for k, v in stats)
        cost_html = (f'<div class="tiles">{tiles_cost}</div><p>{_esc(cost_summary(rep))}</p>'
                     + _table_html(Table("Per run", COST_HEADERS, rows))
                     + f'<p class="muted">{_esc(COST_NOTE)}</p>'
                     + "<ul class='muted'>" + "".join(f"<li>{_esc(g)}</li>" for g in cost_gaps(rep))
                     + "</ul>")
    else:
        cost_html = "<p class='muted'>No usage measured yet.</p>"
    source = "CI runs" if rep.mode == "ci" else "local results"
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>RAG evaluation: executive summary</title><style>{CSS}</style></head>
<body><main>
<h1>RAG evaluation: executive summary</h1>
<div class="muted">Generated {datetime.now():%Y-%m-%d %H:%M} from {source}. Numbers and case ids only.</div>
<div class="summary">{summary}</div>
<h2>Executive summary</h2>{summary_html(rep.summary or executive_summary(rep))}
<h2>Status by layer</h2><div class="tiles">{''.join(tiles)}</div>
<h2>Findings</h2>{findings}
<h2>Cost and efficiency</h2>{cost_html}
<h2>Details</h2>{''.join(details)}
<p class="muted">Regenerate: <code>python -m evals report</code> or <code>python -m evals report --ci</code>.
Findings register: <code>backend/evals/known_findings.json</code>.</p>
</main></body></html>
"""


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ci", action="store_true", help="use the latest completed CI run of each pipeline (gh CLI)")
    ap.add_argument("--branch", help="--ci: only runs on this branch")
    ap.add_argument("--md", type=Path, help=f"Markdown output (default {OUT_DIR / 'summary.md'})")
    ap.add_argument("--html", type=Path, help=f"HTML output (default {OUT_DIR / 'summary.html'})")
    ap.add_argument("--no-html", action="store_true", help="Markdown only")
    ap.add_argument("--no-history", action="store_true",
                    help="don't save this report's findings for the next report's 'since the last report'")
    ap.add_argument("--layers", default="", help=f"comma list, only these layers: {', '.join(LAYER_PREFIXES)} "
                                                 "(used by the CI pipelines for their job summary)")
    args = ap.parse_args(argv)
    rep = Report("ci" if args.ci else "local")
    collect_ci(rep, args.branch) if args.ci else collect_local(rep)
    if args.layers:
        keep = [LAYER_PREFIXES[k.strip()] for k in args.layers.split(",") if k.strip()]
        if bad := [k for k in args.layers.split(",") if k.strip() and k.strip() not in LAYER_PREFIXES]:
            ap.error(f"unknown layers: {', '.join(bad)}")
        rep.layers = [lay for lay in rep.layers if lay.name.startswith(tuple(keep))]
        rep.findings = [f for f in rep.findings if f.layer.startswith(tuple(keep))]
    rep.summary = executive_summary(rep, save_history=not args.layers and not args.no_history)
    suffix = "_ci" if args.ci else ""
    md_path = args.md or OUT_DIR / f"summary{suffix}.md"
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(render_md(rep), encoding="utf-8")
    print(f"markdown: {md_path}")
    if not args.no_html:
        html_path = args.html or OUT_DIR / f"summary{suffix}.html"
        html_path.parent.mkdir(parents=True, exist_ok=True)
        html_path.write_text(render_html(rep), encoding="utf-8")
        print(f"html:     {html_path}")
    for lay in rep.layers:
        print(f"  {STATUS_ICON[lay.status]} {lay.name:<44} {lay.headline[:90]}")
    print(f"  findings: {len(rep.findings)}")
    print(f"\nVerdict: {rep.summary['verdict']}: {rep.summary['reason']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
