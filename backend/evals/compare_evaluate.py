"""Learning exercise: score the same answers with RAGAS's dataset-style API and compare.

Our L4 (ragas_judge.py) calls each metric directly (`metric.ascore(...)`, collections API)
and skips metrics that don't apply to a case. This script does the "classic" RAGAS flow:

    answers jsonl + CSV references
        -> SingleTurnSample per case -> EvaluationDataset
        -> ragas.evaluate(dataset, metrics, llm, embeddings)   # every metric on every row
        -> EvaluationResult -> pandas DataFrame

Same answers, same judge (Qwen2.5-72B), same embeddings (BGE), so differences come from the
API (legacy prompts/metrics, no applicability rules) plus normal judge variation.

    python -m evals.compare_evaluate            # reuse saved evaluate() results if present
    python -m evals.compare_evaluate --rerun    # call the judge again (~5 min)
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import sys
import warnings

import pandas as pd
from langchain_core.embeddings import Embeddings
from langchain_openai import ChatOpenAI

warnings.filterwarnings("ignore", category=DeprecationWarning)  # legacy metrics warn on import

from ragas import EvaluationDataset, RunConfig, SingleTurnSample, evaluate  # noqa: E402
from ragas.embeddings import LangchainEmbeddingsWrapper  # noqa: E402
from ragas.llms import LangchainLLMWrapper  # noqa: E402
from ragas.metrics import (  # noqa: E402  (legacy metric classes, the ones evaluate() understands)
    FactualCorrectness,
    Faithfulness,
    LLMContextPrecisionWithReference,
    LLMContextRecall,
    ResponseRelevancy,
)

from app.config import REPO_ROOT, get_settings  # noqa: E402
from app.embeddings import Embedder  # noqa: E402
from evals.generate import load_or_generate  # noqa: E402
from evals.ragas_judge import JUDGE_MODEL, METRICS, SCORES_DIR, TIMEOUT_S, scores_path  # noqa: E402

# evaluate() names its result columns after metric.name; map them to our names
COLUMN_TO_METRIC = {
    "faithfulness": "faithfulness",
    "answer_relevancy": "answer_relevancy",
    "factual_correctness(mode=recall)": "factual_correctness",
    "factual_correctness": "factual_correctness",
    "context_recall": "context_recall",
    "llm_context_precision_with_reference": "context_precision",
}
SHORT = {"faithfulness": "faith", "answer_relevancy": "relev", "factual_correctness": "fact",
         "context_recall": "ctxrec", "context_precision": "ctxprec"}


class BGELangchain(Embeddings):
    """Our HF BGE embedder as a LangChain Embeddings (legacy RAGAS wants one)."""

    def __init__(self):
        self.embedder = Embedder(get_settings())

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.embedder.embed_documents(texts).tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]

    async def aembed_documents(self, texts):
        return await asyncio.to_thread(self.embed_documents, texts)

    async def aembed_query(self, text):
        return await asyncio.to_thread(self.embed_query, text)


def build_dataset(records: list[dict], references: dict) -> EvaluationDataset:
    """One SingleTurnSample per case: the RAGAS dataset schema."""
    samples = [
        SingleTurnSample(
            user_input=r["question"],
            response=r["answer"],
            retrieved_contexts=r["contexts"],
            reference=references.get(r["id"]) or "",
        )
        for r in records
    ]
    return EvaluationDataset(samples=samples)


def run_evaluate(records: list[dict], references: dict) -> pd.DataFrame:
    s = get_settings()
    llm = LangchainLLMWrapper(ChatOpenAI(model=JUDGE_MODEL, base_url=s.llm_base_url, api_key=s.hf_token,
                                         temperature=0.0, max_tokens=4096, timeout=TIMEOUT_S))
    emb = LangchainEmbeddingsWrapper(BGELangchain())
    metrics = [Faithfulness(), ResponseRelevancy(), FactualCorrectness(mode="recall"),
               LLMContextRecall(), LLMContextPrecisionWithReference()]
    dataset = build_dataset(records, references)
    print(f"evaluate(): {len(dataset)} samples x {len(metrics)} metrics with {JUDGE_MODEL}")
    result = evaluate(dataset, metrics=metrics, llm=llm, embeddings=emb,
                      run_config=RunConfig(max_workers=4, timeout=TIMEOUT_S, max_retries=3))
    df = result.to_pandas()
    df.insert(0, "id", [r["id"] for r in records])
    return df.rename(columns=COLUMN_TO_METRIC)


def _fmt(v) -> str:
    return "  –  " if v is None or pd.isna(v) else f"{v:5.2f}"


def compare(df: pd.DataFrame, ours: dict) -> None:
    our_rows = {r["id"]: r["scores"] for r in ours["rows"]}

    print("\nPer case: ours (direct ascore + applicability) | evaluate() (every metric, every row)")
    head = "  ".join(f"{SHORT[m]:>13}" for m in METRICS)
    print(f"{'case':<6} {head}")
    for _, row in df.iterrows():
        cells = []
        for m in METRICS:
            o, e = our_rows[row["id"]].get(m), row.get(m)
            flag = "*" if (o is None) != pd.isna(e) else " "  # one side scored, the other didn't
            cells.append(f"{_fmt(o)}|{_fmt(e)}{flag}")
        print(f"{row['id']:<6} " + "  ".join(f"{c:>13}" for c in cells))
    print("  * = scored by one API but not the other (usually: a metric that doesn't apply to the case)")

    print(f"\n{'metric':<20} {'ours mean (n)':>15} {'evaluate all (n)':>18} {'evaluate same cases':>20}")
    for m in METRICS:
        o_vals = {i: s[m] for i, s in our_rows.items() if s.get(m) is not None}
        e_all = df[m].dropna()
        e_same = df[df["id"].isin(o_vals)][m].dropna()
        o_mean = sum(o_vals.values()) / len(o_vals) if o_vals else float("nan")
        print(f"{m:<20} {o_mean:8.2f} ({len(o_vals):>2})   {e_all.mean():9.2f} ({len(e_all):>2})   "
              f"{e_same.mean():11.2f} ({len(e_same):>2})")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rerun", action="store_true", help="call evaluate() again even if results are saved")
    args = ap.parse_args()

    answers_path, records = load_or_generate(False)
    ours_path = scores_path(answers_path)
    if not ours_path.exists():
        sys.exit(f"no L4 scores for {answers_path.name}; run `python -m evals.ragas_judge` first")
    ours = json.loads(ours_path.read_text(encoding="utf-8"))

    out = SCORES_DIR / f"evaluate_{answers_path.stem}__{JUDGE_MODEL.split('/')[-1]}.csv"
    if out.exists() and not args.rerun:
        print(f"reusing evaluate() results: {out.name}  (pass --rerun to judge again)")
        df = pd.read_csv(out)
    else:
        with open(REPO_ROOT / "data" / "eval" / "manual_test_cases.csv", encoding="utf-8-sig") as f:
            references = {r["id"]: r["reference_answer"] for r in csv.DictReader(f)}
        df = run_evaluate(records, references)
        SCORES_DIR.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False)
        print(f"saved: {out}")
    compare(df, ours)


if __name__ == "__main__":
    main()
