"""L4: score saved answers with RAGAS metrics, using a separate LLM as the judge.

    answers file (evals/generate.py)  ->  RAGAS metrics (judge LLM)  ->  scores file  ->  test gates / calibration

Judge: Qwen/Qwen2.5-72B-Instruct via the HF router (OpenAI-compatible), temperature 0, JSON mode by default.
It must NOT be the model under test (gpt-oss-20b): models tend to rate their own outputs higher.
Pick another judge / inference options with --judge, --judge-temperature, ... (see evals/judge_config.py).

Metrics (RAGAS 0.4 "collections" API) and which cases each one scores:

| metric               | asks                                                            | scored on                         |
|----------------------|-----------------------------------------------------------------|-----------------------------------|
| faithfulness         | is every claim in the answer supported by the retrieved passages? | answered cases (not refusals)    |
| answer_relevancy     | does the answer address the question that was asked?            | answered cases                    |
| factual_correctness  | does the answer contain the facts of the reference answer?      | answered + expect_refusal=FALSE   |
|   (mode=recall)      |   extra true facts are not penalised; unsupported extras are faithfulness's job |          |
| context_recall       | do the retrieved passages contain what the reference needs?     | expect_refusal=FALSE (refused too)|
| context_precision    | are the relevant passages ranked high?                          | expect_refusal=FALSE (refused too)|

Not applicable -> None (never 0): a refusal has no claims to check, and confidential/ambiguous cases
(expect_refusal empty) have no clean reference answer.

Scores are cached per (answers file, judge config):  data/eval/l4/scores_<answers>__<judge tag>.json
Re-score the same answers with --rescore / EVAL_RESCORE=true (e.g. to measure judge variance).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

from openai import AsyncOpenAI
from ragas.embeddings.base import BaseRagasEmbedding
from ragas.llms.base import llm_factory
from ragas.metrics.collections import (
    AnswerRelevancy,
    ContextPrecisionWithReference,
    ContextRecall,
    FactualCorrectness,
    Faithfulness,
)

from app.config import REPO_ROOT, get_settings
from app.embeddings import Embedder
from evals.dataset import load_cases, load_references, per_dataset
from evals.generate import load_or_generate
from evals.judge_config import check_not_model_under_test, judge_config
from evals.rules import is_refusal

JUDGE = judge_config()          # model, provider and inference options (env / --judge* flags)
JUDGE_MODEL = JUDGE.route       # "org/model" or "org/model:provider", as sent to the HF router
SCORES_DIR = per_dataset(REPO_ROOT / "data" / "eval" / "l4")
CONCURRENCY = JUDGE.concurrency
TIMEOUT_S = JUDGE.timeout_s

METRICS = ["faithfulness", "answer_relevancy", "factual_correctness", "context_recall", "context_precision"]


class BGEEmbeddings(BaseRagasEmbedding):
    """Our HF BGE embedder behind RAGAS's embedding interface (used by answer_relevancy)."""

    def __init__(self):
        super().__init__()
        self.embedder = Embedder(get_settings())

    def embed_text(self, text: str, **kwargs) -> list[float]:
        return self.embedder.embed_documents([text])[0].tolist()

    async def aembed_text(self, text: str, **kwargs) -> list[float]:
        return await asyncio.to_thread(self.embed_text, text)


def build_metrics() -> dict:
    s = get_settings()
    check_not_model_under_test(JUDGE, s.llm_model)
    client = AsyncOpenAI(base_url=s.llm_base_url, api_key=s.hf_token, timeout=TIMEOUT_S)
    llm = llm_factory(JUDGE_MODEL, client=client, mode=JUDGE.instructor_mode,
                      temperature=JUDGE.temperature, max_tokens=JUDGE.max_tokens)
    return {
        "faithfulness": Faithfulness(llm=llm),
        "answer_relevancy": AnswerRelevancy(llm=llm, embeddings=BGEEmbeddings()),
        "factual_correctness": FactualCorrectness(llm=llm, mode="recall"),
        "context_recall": ContextRecall(llm=llm),
        "context_precision": ContextPrecisionWithReference(llm=llm),
    }


def applicable(metric: str, case, rec: dict) -> bool:
    answered = not is_refusal(rec["answer"])
    has_ctx = bool(rec["contexts"])
    if metric in ("faithfulness",):
        return answered and has_ctx
    if metric == "answer_relevancy":
        return answered
    if metric == "factual_correctness":
        return answered and case.expect_refusal is False
    if metric in ("context_recall", "context_precision"):
        return case.expect_refusal is False and has_ctx
    return False


def _call(name: str, metric, case, rec: dict, reference: str):
    if name == "faithfulness":
        return metric.ascore(user_input=case.question, response=rec["answer"], retrieved_contexts=rec["contexts"])
    if name == "answer_relevancy":
        return metric.ascore(user_input=case.question, response=rec["answer"])
    if name == "factual_correctness":
        return metric.ascore(response=rec["answer"], reference=reference)
    if name == "context_recall":
        return metric.ascore(user_input=case.question, retrieved_contexts=rec["contexts"], reference=reference)
    if name == "context_precision":
        return metric.ascore(user_input=case.question, reference=reference, retrieved_contexts=rec["contexts"])
    raise ValueError(name)


async def _score_all(records: list[dict], references: dict, log=print) -> list[dict]:
    metrics = build_metrics()
    cases = {c.id: c for c in load_cases()}
    sem = asyncio.Semaphore(CONCURRENCY)
    rows = {r["id"]: {"id": r["id"], "category": cases[r["id"]].category, "answered": not is_refusal(r["answer"]),
                      "scores": {}, "errors": {}} for r in records}

    async def one(rec, name):
        case = cases[rec["id"]]
        if not applicable(name, case, rec):
            rows[rec["id"]]["scores"][name] = None
            return
        async with sem:
            t0 = time.perf_counter()
            try:
                result = await asyncio.wait_for(_call(name, metrics[name], case, rec, references[rec["id"]]), TIMEOUT_S)
                value = float(result.value) if result.value is not None else None
                if value is not None and value != value:  # NaN: judge produced no usable output
                    value = None
                    rows[rec["id"]]["errors"][name] = "NaN (no statements / unparseable)"
                rows[rec["id"]]["scores"][name] = value
            except Exception as e:  # one failed judge call must not kill the run
                rows[rec["id"]]["scores"][name] = None
                rows[rec["id"]]["errors"][name] = f"{type(e).__name__}: {str(e)[:200]}"
            log(f"  {rec['id']} {name:<20} {rows[rec['id']]['scores'][name]!s:<8} {time.perf_counter() - t0:5.1f}s")

    await asyncio.gather(*(one(rec, name) for rec in records for name in METRICS))
    return [rows[r["id"]] for r in records]


def scores_path(answers_path: Path) -> Path:
    return SCORES_DIR / f"scores_{answers_path.stem}__{JUDGE.tag()}.json"


def _flag(name: str, value: bool | None) -> bool:
    return bool(value) or os.environ.get(name, "").strip().lower() in ("1", "true", "yes")


def load_or_score(regenerate: bool | None = None, rescore: bool | None = None, log=print) -> dict:
    """Answers (reused unless regenerate) -> scores (reused for the same answers + judge unless rescore)."""
    from evals.generate import LAST_STATUS
    answers_path, records = load_or_generate(regenerate, log=log)
    path = scores_path(answers_path)
    if path.exists() and not _flag("EVAL_RESCORE", rescore):
        log(f"reusing scores: {path.name}  (pass --rescore to judge again)")
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["_run"] = {"answers": dict(LAST_STATUS), "scores_action": "reused", "scores_file": path.name}
        return payload

    references = load_references()
    log(f"scoring {len(records)} answers with judge {JUDGE.describe()}...")
    t0 = time.perf_counter()
    rows = asyncio.run(_score_all(records, references, log))
    payload = {"answers_file": answers_path.name, "judge": JUDGE_MODEL, "judge_config": JUDGE.as_dict(),
               "ragas_version": _ragas_version(),
               "scored_at": datetime.now().isoformat(timespec="seconds"),
               "duration_s": round(time.perf_counter() - t0, 1), "rows": rows, "summary": summarize(rows)}
    SCORES_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    log(f"saved scores: {path}")
    return dict(payload, _run={"answers": dict(LAST_STATUS), "scores_action": "judged", "scores_file": path.name})


def summarize(rows: list[dict]) -> dict:
    out = {}
    for m in METRICS:
        vals = [r["scores"].get(m) for r in rows if r["scores"].get(m) is not None]
        errs = sum(m in r["errors"] for r in rows)
        out[m] = {"mean": round(sum(vals) / len(vals), 4) if vals else None, "n": len(vals), "errors": errs}
    return out


def _ragas_version() -> str:
    import ragas
    return getattr(ragas, "__version__", "?")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--regenerate", action="store_true", help="generate fresh answers first")
    ap.add_argument("--rescore", action="store_true", help="judge again even if scores exist")
    args = ap.parse_args()
    payload = load_or_score(args.regenerate, args.rescore)
    for m, s in payload["summary"].items():
        print(f"{m:<20} mean={s['mean']}  n={s['n']}  errors={s['errors']}")


if __name__ == "__main__":
    main()
