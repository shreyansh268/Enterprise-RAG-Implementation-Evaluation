"""Short commands for the eval suite: python -m evals <layer> [dataset] [extra pytest options]

    layer     l2 | l3 | l4 | l4-deepeval | all (l2 + l3 + l4) | unit
    dataset   gold (default) | silver | prod | path/to/cases.csv
    extra     passed straight to pytest, e.g. --rescore, --regenerate, -k TC05,
              or L4 judge options: --judge llama70b, --judge-max-tokens 8192, ... (see evals/judge_config.py)

    python -m evals judges              list judge aliases and the judge config in effect
    python -m evals compare-judges [dataset] [--run JUDGE ...]
                                        compare judges on the same answers + append to the log
    python -m evals compare-frameworks  DeepEval vs RAGAS on the same answers + vs manual verdicts
    python -m evals check gold|silver|prod
                                        full check: L2 + L3 + L4 (fresh answers) + gates vs the dataset's
                                        baselines. Options (--reuse, --set-baseline...): see evals/check.py
    python -m evals prod                shortcut for  check prod  (production drift monitoring)

Examples (from backend/, venv active):
    python -m evals l2                  L2 retrieval on gold
    python -m evals l4 silver           L4 RAGAS on silver (reuses saved answers + scores)
    python -m evals l4 silver --rescore judge the saved silver answers again
    python -m evals all silver          L2 + L3 + L4 on silver
    python -m evals l4 --judge llama70b judge gold answers with Llama-3.3-70B (own scores cache)
    python -m evals l4 --judge openai/gpt-oss-120b:cerebras --judge-max-tokens 8192
    python -m evals l4-deepeval         L4 DeepEval on the same saved gold answers (--rescore: judge again)
    python -m evals unit                unit tests (no network)

It prints the full pytest command it runs, so you can always see what happened.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

BACKEND = Path(__file__).resolve().parent.parent

LAYERS = {
    "l2": ["evals/test_retrieval.py", "-m", "eval"],
    "l3": ["evals/test_answers.py", "-m", "eval"],
    "l4": ["evals/test_ragas.py", "-m", "l4"],
    "l4-deepeval": ["evals/test_deepeval.py", "-m", "l4_deepeval"],
    "all": ["evals", "-m", "eval or l4"],
    "unit": ["tests"],
}


def main(argv: list[str]) -> int:
    if argv and argv[0].lower() == "judges":
        from evals.judge_config import print_judges
        print_judges()
        return 0
    if argv and argv[0].lower() in ("check", "prod"):
        from evals.check import main as check_main
        return check_main(argv[1:] if argv[0].lower() == "check" else ["prod", *argv[1:]])
    if argv and argv[0].lower() == "compare-frameworks":
        cmd = [sys.executable, "-m", "evals.compare_frameworks", *argv[1:]]
        print(f"> python {' '.join(cmd[1:])}\n", flush=True)
        return subprocess.call(cmd, cwd=BACKEND)
    if argv and argv[0].lower() == "compare-judges":
        rest = argv[1:]
        cmd = [sys.executable, "-m", "evals.compare_judges"]
        if rest and not rest[0].startswith("-"):
            cmd += ["--cases", rest[0]]
            rest = rest[1:]
        cmd += rest
        print(f"> python {' '.join(cmd[1:])}\n", flush=True)
        return subprocess.call(cmd, cwd=BACKEND)
    if not argv or argv[0] in ("-h", "--help") or argv[0].lower() not in LAYERS:
        print(__doc__)
        return 0 if argv and argv[0] in ("-h", "--help") else 2
    layer, rest = argv[0].lower(), argv[1:]
    cmd = [sys.executable, "-m", "pytest", *LAYERS[layer]]
    if layer != "unit":
        dataset = "gold"
        if rest and not rest[0].startswith("-"):
            dataset, rest = rest[0], rest[1:]
        cmd += ["-s", "--cases", dataset]
    cmd += rest
    shown = " ".join(f'"{a}"' if " " in a else a for a in ["python", *cmd[1:]])
    print(f"> {shown}\n", flush=True)
    return subprocess.call(cmd, cwd=BACKEND)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
