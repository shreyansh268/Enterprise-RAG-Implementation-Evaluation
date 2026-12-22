"""L4 DeepEval layer: score the SAME saved answers as the RAGAS layer, with DeepEval metrics.

Purpose: compare the two frameworks like for like. Everything except the framework is held fixed:
    same answers file (data/eval/answers/LATEST)    same judge model + options (evals/judge_config.py)
    same reference answers (the cases CSV)          same "which cases does a metric apply to" rules
                                                    (ragas_judge.applicable)
so any difference in the scores comes from how DeepEval and RAGAS measure.

Metric mapping (RAGAS name -> DeepEval metric). Scores use the RAGAS names so both files line up.

| metric              | RAGAS 0.4                                | DeepEval 4.3                                        |
|---------------------|------------------------------------------|-----------------------------------------------------|
| faithfulness        | Faithfulness: claims vs passages         | FaithfulnessMetric: claims vs "truths" from passages|
| answer_relevancy    | AnswerRelevancy: judge writes questions  | AnswerRelevancyMetric: judge labels each statement  |
|                     | from the answer, cosine to the real one  | of the answer relevant / not (no embeddings)        |
| factual_correctness | FactualCorrectness (recall): reference   | GEval "Correctness": judge follows our evaluation   |
|                     | claims found in the answer               | steps (DeepEval has no built-in equivalent)         |
| context_recall      | ContextRecall: reference sentences       | ContextualRecallMetric: same idea                   |
|                     | attributable to the passages             |                                                     |
| context_precision   | ContextPrecisionWithReference            | ContextualPrecisionMetric: relevant passages ranked |
|                     |                                          | high (weighted by rank)                             |

DeepEval also returns a REASON per score; those are saved in the (gitignored) scores file.

Privacy: DeepEval telemetry is switched off before DeepEval is imported, the metrics run in "llm"
eval mode (no hosted Confident AI / Jev model), and nothing is sent to Confident AI. The only calls
go to the judge on the HF router, same as the RAGAS layer.

Scores are cached per (answers file, judge):  data/eval/l4_deepeval[/<dataset>]/scores_<answers>__<judge tag>.json

Usage (from backend/):
    python -m evals.deepeval_judge              score LATEST answers (reuses cached scores)
    python -m evals.deepeval_judge --rescore    judge again
    python -m evals.compare_frameworks          DeepEval vs RAGAS vs manual verdicts, same answers
"""

from __future__ import annotations

import os

os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "1")   # before any deepeval import
os.environ.setdefault("DEEPEVAL_EVAL_MODE", "llm")
os.environ.setdefault("DEEPEVAL_UPDATE_WARNING_OPT_IN", "0")

import argparse  # noqa: E402
import asyncio  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from datetime import datetime  # noqa: E402
from pathlib import Path  # noqa: E402

from deepeval.metrics import (  # noqa: E402
    AnswerRelevancyMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    FaithfulnessMetric,
    GEval,
)
from deepeval.models.base_model import DeepEvalBaseLLM  # noqa: E402
from deepeval.test_case import LLMTestCase, SingleTurnParams  # noqa: E402
from openai import AsyncOpenAI, OpenAI  # noqa: E402

from app.config import REPO_ROOT, get_settings  # noqa: E402
from evals.dataset import load_cases, load_references, per_dataset  # noqa: E402
from evals.generate import latest_path, read_answers  # noqa: E402
from evals.judge_config import check_not_model_under_test, judge_config  # noqa: E402
from evals.ragas_judge import METRICS, applicable, summarize  # noqa: E402
from evals.rules import is_refusal  # noqa: E402

JUDGE = judge_config()
SCORES_DIR = per_dataset(REPO_ROOT / "data" / "eval" / "l4_deepeval")
THRESHOLD = 0.7   # DeepEval's own pass/fail per metric; we keep the raw score and gate elsewhere

# DeepEval has no "factual correctness": GEval with explicit steps is its idiom for a custom metric.
# The steps mirror RAGAS FactualCorrectness in recall mode, so the two are comparable.
CORRECTNESS_STEPS = [
    "Split the expected output into its separate facts.",
    "For each fact, check whether the actual output states it. Same meaning counts; wording may differ.",
    "Do not penalise extra details in the actual output unless they contradict the expected output.",
    "The score is the share of expected facts the actual output states. A contradiction of an expected "
    "fact counts as that fact missing.",
]


class HFRouterJudge(DeepEvalBaseLLM):
    """The judge from evals/judge_config.py (HF router, OpenAI-compatible) behind DeepEval's model interface."""

    def __init__(self, cfg=JUDGE):
        self.cfg = cfg
        self.token = get_settings().hf_token
        super().__init__(cfg.route)

    def load_model(self):
        base = get_settings().llm_base_url
        return (OpenAI(base_url=base, api_key=self.token, timeout=self.cfg.timeout_s),
                AsyncOpenAI(base_url=base, api_key=self.token, timeout=self.cfg.timeout_s))

    # Retries when the JSON doesn't fit DeepEval's schema. Seen with Qwen at temperature 0: {"cclaims": [...]}.
    # RAGAS gets the same protection from instructor; DeepEval's custom-model path has none of its own.
    SCHEMA_RETRIES = 2

    def _kwargs(self, messages: list[dict], schema) -> dict:
        kw = {"model": self.cfg.route, "messages": messages,
              "temperature": self.cfg.temperature, "max_tokens": self.cfg.max_tokens}
        if schema is not None and self.cfg.mode == "json":
            kw["response_format"] = {"type": "json_object"}
        return kw

    @staticmethod
    def _validate(text: str, schema):
        start, end = text.find("{"), text.rfind("}")
        return schema.model_validate_json(text[start:end + 1])

    @staticmethod
    def _retry_message(err: Exception, schema) -> dict:
        return {"role": "user", "content": (
            f"That JSON does not match the required format ({str(err)[:300]}). Return ONLY JSON matching "
            f"this JSON schema, with exactly these keys:\n{json.dumps(schema.model_json_schema())}")}

    def generate(self, prompt: str, schema=None):
        messages = [{"role": "user", "content": prompt}]
        for attempt in range(self.SCHEMA_RETRIES + 1):
            text = self.model[0].chat.completions.create(**self._kwargs(messages, schema)).choices[0].message.content or ""
            if schema is None:
                return text
            try:
                return self._validate(text, schema)
            except Exception as e:
                messages += [{"role": "assistant", "content": text}, self._retry_message(e, schema)]
        return text   # still invalid: DeepEval parses the raw text and reports the error

    async def a_generate(self, prompt: str, schema=None):
        messages = [{"role": "user", "content": prompt}]
        for attempt in range(self.SCHEMA_RETRIES + 1):
            resp = await self.model[1].chat.completions.create(**self._kwargs(messages, schema))
            text = resp.choices[0].message.content or ""
            if schema is None:
                return text
            try:
                return self._validate(text, schema)
            except Exception as e:
                messages += [{"role": "assistant", "content": text}, self._retry_message(e, schema)]
        return text

    def get_model_name(self) -> str:
        return self.cfg.route


def build_metrics(judge: DeepEvalBaseLLM) -> dict:
    """Fresh metric objects. DeepEval metrics keep state (score, reason) on the object: one per call."""
    common = {"model": judge, "threshold": THRESHOLD, "include_reason": True, "async_mode": True}
    return {
        "faithfulness": lambda: FaithfulnessMetric(**common),
        "answer_relevancy": lambda: AnswerRelevancyMetric(**common),
        "factual_correctness": lambda: GEval(
            name="Correctness", evaluation_steps=CORRECTNESS_STEPS, model=judge, threshold=THRESHOLD,
            evaluation_params=[SingleTurnParams.ACTUAL_OUTPUT, SingleTurnParams.EXPECTED_OUTPUT]),
        "context_recall": lambda: ContextualRecallMetric(**common),
        "context_precision": lambda: ContextualPrecisionMetric(**common),
    }


def _test_case(case, rec: dict, reference: str) -> LLMTestCase:
    return LLMTestCase(input=case.question, actual_output=rec["answer"], expected_output=reference or None,
                       retrieval_context=rec["contexts"] or None)


async def _score_all(records: list[dict], references: dict, log=print) -> list[dict]:
    judge = HFRouterJudge()
    factories = build_metrics(judge)
    cases = {c.id: c for c in load_cases()}
    sem = asyncio.Semaphore(JUDGE.concurrency)
    rows = {r["id"]: {"id": r["id"], "category": cases[r["id"]].category, "answered": not is_refusal(r["answer"]),
                      "scores": {}, "errors": {}, "reasons": {}} for r in records}

    async def one(rec, name):
        case, row = cases[rec["id"]], rows[rec["id"]]
        if not applicable(name, case, rec):   # same rule as the RAGAS layer: refusals have no claims, etc.
            row["scores"][name] = None
            return
        async with sem:
            t0 = time.perf_counter()
            metric = factories[name]()
            try:
                await asyncio.wait_for(
                    metric.a_measure(_test_case(case, rec, references[rec["id"]]), _show_indicator=False),
                    JUDGE.timeout_s)
                value = metric.score
                verdicts = getattr(metric, "verdicts", None)
                if name == "context_precision" and verdicts is not None and len(verdicts) != len(rec["contexts"]):
                    # Seen on TC12: the judge returned an empty verdict list (valid JSON, so no retry) and
                    # DeepEval scored it 0.00 with a reason saying there were no passages. Not a real score.
                    row["errors"][name] = f"judge returned {len(verdicts)} verdicts for {len(rec['contexts'])} passages"
                    value = None
                elif value is None or value != value:
                    row["errors"][name] = "no score (unparseable judge output)"
                    value = None
                row["scores"][name] = None if value is None else float(value)
                row["reasons"][name] = metric.reason
            except Exception as e:  # one failed judge call must not kill the run
                row["scores"][name] = None
                row["errors"][name] = f"{type(e).__name__}: {str(e)[:200]}"
            log(f"  {rec['id']} {name:<20} {row['scores'][name]!s:<8} {time.perf_counter() - t0:5.1f}s")

    await asyncio.gather(*(one(rec, name) for rec in records for name in METRICS))
    return [rows[r["id"]] for r in records]


def scores_path(answers_path: Path) -> Path:
    return SCORES_DIR / f"scores_{answers_path.stem}__{JUDGE.tag()}.json"


def load_or_score(rescore: bool = False, log=print) -> dict:
    """Score the LATEST answers file (never generates answers: this layer judges what RAGAS judged)."""
    answers_path = latest_path()
    if answers_path is None:
        sys.exit("no saved answers: run the RAGAS layer first (python -m evals l4) to generate them")
    path = scores_path(answers_path)
    if path.exists() and not rescore:
        log(f"reusing scores: {path.name}  (pass --rescore to judge again)")
        return json.loads(path.read_text(encoding="utf-8"))

    check_not_model_under_test(JUDGE, get_settings().llm_model)
    records, references = read_answers(answers_path), load_references()
    log(f"DeepEval: scoring {len(records)} answers from {answers_path.name} with judge {JUDGE.describe()}...")
    t0 = time.perf_counter()
    rows = asyncio.run(_score_all(records, references, log))
    import deepeval
    payload = {"framework": "deepeval", "deepeval_version": deepeval.__version__,
               "answers_file": answers_path.name, "judge": JUDGE.route, "judge_config": JUDGE.as_dict(),
               "scored_at": datetime.now().isoformat(timespec="seconds"),
               "duration_s": round(time.perf_counter() - t0, 1), "rows": rows, "summary": summarize(rows)}
    SCORES_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    log(f"saved scores: {path}")
    return payload


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rescore", action="store_true", help="judge again even if scores exist")
    args = ap.parse_args()
    payload = load_or_score(args.rescore)
    for m, s in payload["summary"].items():
        print(f"{m:<20} mean={s['mean']}  n={s['n']}  errors={s['errors']}")


if __name__ == "__main__":
    main()
