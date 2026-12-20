"""L4: LLM-judge quality gates with RAGAS (opt-in: costs judge calls).

Run (from backend/):
    pytest evals -m l4 -s                     reuse saved answers + saved scores
    pytest evals -m l4 -s --rescore           judge the same answers again
    pytest evals -m l4 -s --regenerate        fetch NEW answers from the RAG system, then judge them

Answers come from evals/generate.py, scores from evals/ragas_judge.py (default judge: Qwen2.5-72B-Instruct;
pick another with --judge / --judge-* options, see evals/judge_config.py).
A plain `pytest evals` skips this file.

Gates are on the MEAN of each metric (like MRR): single judge scores are noisy, a falling average is
a real signal. Thresholds = first calibrated baseline minus a margin; re-baseline after deliberate
changes. Per-case scores are printed in the "L4 RAGAS report" for diagnosis.
"""

import pytest

from evals.ragas_judge import METRICS

pytestmark = pytest.mark.l4

# PROVISIONAL gates = first baseline (answers_20261219_135010, Qwen2.5-72B judge) minus a margin.
# Judge variance is not measured yet (rescore the same answers a few times, then tighten/loosen).
# See docs/testing/automation-l4-ragas.md.
THRESHOLDS = {
    "faithfulness": 0.90,          # baseline 0.96; agrees with manual Grounded 14/15
    "answer_relevancy": 0.70,      # baseline 0.79; weak signal (BGE scores compressed, partial answers -> 0)
    "factual_correctness": None,   # baseline 0.61; NOT calibrated: references contain extras -> false fails
    "context_recall": 0.80,        # baseline 0.89; matches L2 recall except one verified judge error (TC25)
    "context_precision": 0.72,     # baseline 0.81
}
MAX_JUDGE_ERROR_RATE = 0.10  # more than 10% failed/unparseable judge calls = the judge is unreliable


def test_judge_reliability(l4_scores):
    """The judge must return usable scores: errors/NaN are reported, never silently counted as 0 or 1."""
    rows = l4_scores["rows"]
    attempted = sum(1 for r in rows for m in METRICS if r["scores"].get(m) is not None or m in r["errors"])
    errors = sum(len(r["errors"]) for r in rows)
    rate = errors / attempted if attempted else 0.0
    assert rate <= MAX_JUDGE_ERROR_RATE, (
        f"{errors}/{attempted} judge calls failed ({rate:.0%}): "
        + "; ".join(f"{r['id']} {m}: {e}" for r in rows for m, e in r["errors"].items())[:800]
    )


@pytest.mark.parametrize("metric", METRICS)
def test_metric_mean(metric, l4_scores, aggregates):
    """Mean score over the cases this metric applies to must stay at or above its threshold."""
    s = l4_scores["summary"][metric]
    aggregates[f"l4 {metric}"] = s["mean"]
    if s["mean"] is None:
        pytest.skip(f"{metric}: no scored cases")
    threshold = THRESHOLDS[metric]
    if threshold is None:
        pytest.skip(f"{metric}: mean {s['mean']:.3f} over {s['n']} cases - no threshold set yet (baseline run)")
    worst = sorted(((r["id"], r["scores"][metric]) for r in l4_scores["rows"] if r["scores"].get(metric) is not None),
                   key=lambda kv: kv[1])[:5]
    assert s["mean"] >= threshold, (
        f"{metric} mean {s['mean']:.3f} < {threshold} over {s['n']} cases. Worst: "
        + ", ".join(f"{cid}={v:.2f}" for cid, v in worst)
    )
