"""Generate RAG answers for every eval case ONCE and save them, so scoring never regenerates.

Why separate generation from scoring:
- Judging (L4) is slow and costs judge calls; re-scoring with a new metric or judge should reuse the
  same answers instead of calling the RAG LLM again.
- Answers vary between runs (L3 finding F9). Manual verdicts and judge scores must refer to the SAME
  answer text, or calibration compares two different things.

Files (gitignored):
    data/eval/answers/answers_YYYYMMDD_HHMMSS.jsonl   one line per case
    data/eval/answers/LATEST                          name of the file to use by default

Usage (from backend/):
    python -m evals.generate                 reuse LATEST if it exists, else generate
    python -m evals.generate --regenerate    always generate a fresh answers file
    pytest evals -m l4 --regenerate          same flag for the L4 test session
    $env:EVAL_REGENERATE = "true"            same, via environment
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

from app.config import REPO_ROOT, get_settings
from app.rag import RAG
from evals.dataset import load_cases, per_dataset

ANSWERS_DIR = per_dataset(Path(os.environ.get("EVAL_ANSWERS_DIR", REPO_ROOT / "data" / "eval" / "answers")))
LATEST = ANSWERS_DIR / "LATEST"


def regenerate_requested(flag: bool | None = None) -> bool:
    """CLI/pytest flag wins; otherwise EVAL_REGENERATE=true/1/yes."""
    if flag:
        return True
    return os.environ.get("EVAL_REGENERATE", "").strip().lower() in ("1", "true", "yes")


def latest_path() -> Path | None:
    if LATEST.exists():
        p = ANSWERS_DIR / LATEST.read_text(encoding="utf-8").strip()
        if p.exists():
            return p
    return None


def read_answers(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def generate(log=print) -> Path:
    """Run the real RAG pipeline (same settings as the app, LLM at temperature 0) on every case."""
    settings = get_settings()
    rag = RAG(settings.model_copy(update={"llm_temperature": 0.0}))
    cases = load_cases()
    ANSWERS_DIR.mkdir(parents=True, exist_ok=True)
    path = ANSWERS_DIR / f"answers_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jsonl"
    config = {"llm_model": settings.llm_model, "embedding_model": settings.embedding_model,
              "top_k": settings.top_k, "min_score": settings.min_score, "chunk_size": settings.chunk_size,
              "llm_temperature": 0.0}
    with open(path, "w", encoding="utf-8") as f:
        for i, case in enumerate(cases, start=1):
            t0 = time.perf_counter()
            res = rag.answer(case.question)
            rec = {"id": case.id, "question": case.question, "answer": res.answer,
                   "contexts": res.contexts, "sources": res.sources, "cited": res.cited,
                   "timings": res.timings, "config": config,
                   "generated_at": datetime.now().isoformat(timespec="seconds")}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            log(f"  [{i:>2}/{len(cases)}] {case.id} {time.perf_counter() - t0:5.1f}s  {res.answer[:60]!r}")
    LATEST.write_text(path.name, encoding="utf-8")
    return path


# What the last load_or_generate() call did, for the run summary: action, file, seconds.
LAST_STATUS: dict = {}


def load_or_generate(regenerate: bool | None = None, log=print) -> tuple[Path, list[dict]]:
    """Reuse the LATEST answers file unless regeneration is requested (or none exists yet)."""
    t0 = time.perf_counter()
    path = None if regenerate_requested(regenerate) else latest_path()
    if path is None:
        log("generating answers (this calls the RAG LLM once per case)...")
        path = generate(log)
        action = "generated"
    else:
        log(f"reusing answers: {path.name}  (pass --regenerate to fetch new ones)")
        action = "reused"
    records = read_answers(path)
    LAST_STATUS.update(action=action, file=path.name, n=len(records), seconds=time.perf_counter() - t0)
    return path, records


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--regenerate", action="store_true", help="generate a fresh answers file")
    args = ap.parse_args()
    from evals import usage
    from evals.dataset import cases_path
    usage.install()
    path, records = load_or_generate(args.regenerate)
    short = {"manual_test_cases": "gold", "silver_test_cases": "silver", "production_test_cases": "prod"}
    usage.write(f"generate-{short.get(cases_path().stem, cases_path().stem)}", tests=len(records))
    print(f"{len(records)} answers in {path}")


if __name__ == "__main__":
    main()
