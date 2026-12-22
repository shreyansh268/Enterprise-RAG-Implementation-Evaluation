"""One command for a full check of any dataset: L2 + L3 + L4 in one session, then the regression gates.

    python -m evals check gold|silver|prod   fresh answers, run all layers, compare with the baselines
    python -m evals prod                     shortcut for  check prod  (production drift monitoring)

Options (anything else goes to pytest, e.g. --judge llama70b, -k TC05):
    --reuse              L4: reuse the saved answers + scores (fast; no drift signal for L4)
    --set-baseline       run, then make THIS run the dataset's new baseline (after a deliberate change)
    --no-gate            run only, skip the comparison
    --quiet              pytest output to a log file, not the screen (CI: the output holds questions
                         and answers, and the repo is public)
    --summary-md FILE    also append the gate reports (numbers + case ids only) to FILE

What it runs, in ONE pytest session (one run file):
    L2  evals/test_retrieval.py   retrieval: hit@k, MRR, section recall, MIN_SCORE threshold
    L3  evals/test_answers.py     answer rules: refusals, required / forbidden facts, citations
    L4  evals/test_ragas.py       RAGAS judge on FRESH answers (--regenerate), so changes in the answers show up

Then the gates (exit 1 if either finds a regression), with the dataset's baselines:
    L2 + L3  evals/ci_gate.py  vs evals/baselines/<dataset>.json      (gold.json, silver.json, prod.json)
    L4       evals/l4_gate.py  vs evals/baselines/l4_<dataset>.json   (the judge comes from this baseline,
                                                                       unless you pass --judge)
pytest's own exit code is printed but doesn't decide: cases that fail today are in the baselines.
"""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import time
from contextlib import redirect_stdout
from pathlib import Path

from app.config import REPO_ROOT
from evals.dataset import DATASETS, DEFAULT_CASES

BACKEND = Path(__file__).resolve().parent.parent
BASELINES = Path(__file__).resolve().parent / "baselines"
CHECKABLE = ("gold", "silver", "prod")
OWN_FLAGS = {"--reuse", "--set-baseline", "--no-gate", "--quiet"}


def subfolder(dataset: str) -> str:
    """Same rule as dataset.per_dataset: gold uses the base folders, other sets a subfolder named after the CSV."""
    path = DATASETS[dataset]
    return "" if path.resolve() == DEFAULT_CASES.resolve() else path.stem


def runs_dir(dataset: str) -> Path:
    return Path(os.environ.get("EVAL_RUNS_DIR", REPO_ROOT / "data" / "eval" / "runs")) / subfolder(dataset)


def scores_dir(dataset: str) -> Path:
    return REPO_ROOT / "data" / "eval" / "l4" / subfolder(dataset)


def newest(folder: Path, pattern: str, since: float | None = None) -> Path | None:
    files = [p for p in folder.glob(pattern) if since is None or p.stat().st_mtime >= since]
    return max(files, key=lambda p: p.stat().st_mtime) if files else None


def main(argv: list[str]) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    if not argv or argv[0] not in CHECKABLE:
        print(__doc__)
        return 2
    dataset, argv = argv[0], argv[1:]
    flags = {a for a in argv if a in OWN_FLAGS}
    summary_md, rest = None, []
    it = iter(argv)
    for a in it:
        if a == "--summary-md":
            summary_md = next(it, None)
        elif a not in OWN_FLAGS:
            rest.append(a)

    cases = DATASETS[dataset]
    if not cases.exists():
        build = {"silver": "python -m evals.synth", "prod": "python -m evals.synth --prod"}.get(dataset, "")
        print(f"no {dataset} cases at {cases}" + (f"\nbuild them first:  {build}" if build else ""))
        return 2
    l23_baseline, l4_baseline = BASELINES / f"{dataset}.json", BASELINES / f"l4_{dataset}.json"

    env = dict(os.environ)
    if "--judge" not in rest and l4_baseline.exists():
        from evals.l4_gate import JUDGE_ENV
        cfg = json.loads(l4_baseline.read_text(encoding="utf-8"))["judge_config"]
        env.update({var: str(cfg[key]) for key, var in JUDGE_ENV.items() if cfg.get(key) is not None})
        print(f"L4 judge from {l4_baseline.name}: {cfg.get('route')}")

    cmd = [sys.executable, "-m", "pytest", "evals/test_retrieval.py", "evals/test_answers.py", "evals/test_ragas.py",
           "-m", "eval or l4", "-s", "-p", "no:cacheprovider", "--cases", dataset,
           *([] if "--reuse" in flags else ["--regenerate"]), *rest]
    print("> python " + " ".join(f'"{a}"' if " " in a else a for a in cmd[1:]), flush=True)

    start = time.time()
    if "--quiet" in flags:
        log = Path(os.environ.get("RUNNER_TEMP", runs_dir(dataset))) / f"{dataset}_check_pytest.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        with open(log, "w", encoding="utf-8") as f:
            code = subprocess.call(cmd, cwd=BACKEND, env=env, stdout=f, stderr=subprocess.STDOUT)
        last = [line for line in log.read_text(encoding="utf-8").splitlines() if line.strip()][-1:]
        print(f"pytest output in {log} (not shown: it holds questions and answers)\n{''.join(last)}")
    else:
        code = subprocess.call(cmd, cwd=BACKEND, env=env)
    print(f"pytest exit code: {code} (case failures are expected; the gates decide)\n", flush=True)

    run = newest(runs_dir(dataset), "run_*.json", since=start - 1)
    scores = newest(scores_dir(dataset), "scores_*.json", since=None if "--reuse" in flags else start - 1)
    if run is None:
        print(f"no run file was saved in {runs_dir(dataset)}: pytest crashed before the end")
        return 1
    print(f"run file:    {run}\nscores file: {scores}\n")

    from evals import ci_gate, l4_gate
    if "--set-baseline" in flags:
        with redirect_stdout(io.StringIO()):
            ci_gate.main(["snapshot", str(run), str(l23_baseline)])
            if scores:
                l4_gate.main(["snapshot", str(scores), str(l4_baseline)])
        print(f"baselines written: {l23_baseline}" + (f", {l4_baseline}" if scores else " (no L4 scores)"))
        return 0
    if "--no-gate" in flags:
        return 0

    md = ["--summary-md", summary_md] if summary_md else []
    failed = 0
    if l23_baseline.exists():
        failed |= ci_gate.main(["compare", str(run), str(l23_baseline), "--label", f"{dataset} L2 + L3", *md])
    else:
        print(f"no L2/L3 baseline ({l23_baseline.name}): run  python -m evals check {dataset} --set-baseline")
    print()
    if not scores:
        print("no L4 scores file from this run: L4 didn't run (judge failed to start?)")
        failed = 1
    elif l4_baseline.exists():
        failed |= l4_gate.main(["compare", str(scores), str(l4_baseline), "--label", f"{dataset} L4", *md])
    else:
        print(f"no L4 baseline ({l4_baseline.name}): run  python -m evals check {dataset} --set-baseline")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
