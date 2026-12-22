"""L4 DeepEval layer: the same saved answers as the RAGAS layer, scored with DeepEval (opt-in).

Run (from backend/):
    pytest evals -m l4_deepeval -s             reuse saved DeepEval scores (or score once)
    python -m evals.deepeval_judge --rescore   judge again
    python -m evals.compare_frameworks         compare with RAGAS and the manual verdicts (no judge calls)

Gates: judge reliability only. The metric means are REPORTED, not gated: DeepEval's scores aren't
calibrated against the manual verdicts yet, and its scale differs from RAGAS's, so the RAGAS
thresholds in test_ragas.py don't carry over. Calibrate first (compare_frameworks), then add gates.
"""

import os

import pytest

pytestmark = pytest.mark.l4_deepeval

MAX_JUDGE_ERROR_RATE = 0.10   # same limit as the RAGAS layer


@pytest.fixture(scope="module")
def deepeval_scores(request, settings):
    if not settings.hf_token:
        pytest.skip("HF_TOKEN missing in .env")
    from evals.deepeval_judge import load_or_score
    rescore = request.config.getoption("--rescore") or os.environ.get("EVAL_RESCORE", "").lower() in ("1", "true", "yes")
    return load_or_score(rescore=rescore)


def test_deepeval_judge_reliability(deepeval_scores):
    rows = deepeval_scores["rows"]
    errors = sum(len(r["errors"]) for r in rows)
    attempted = sum(1 for r in rows for v in r["scores"].values() if v is not None) + errors
    rate = errors / attempted if attempted else 0.0
    assert rate <= MAX_JUDGE_ERROR_RATE, (
        f"{errors}/{attempted} DeepEval judge calls failed ({rate:.0%}): "
        + "; ".join(f"{r['id']} {m}: {e}" for r in rows for m, e in r["errors"].items())[:800])


@pytest.mark.parametrize("metric", ["faithfulness", "answer_relevancy", "factual_correctness",
                                    "context_recall", "context_precision"])
def test_deepeval_metric_mean(metric, deepeval_scores):
    s = deepeval_scores["summary"][metric]
    if s["mean"] is None:
        pytest.skip(f"{metric}: no scored cases")
    worst = sorted(((r["id"], r["scores"][metric]) for r in deepeval_scores["rows"]
                    if r["scores"].get(metric) is not None), key=lambda kv: kv[1])[:5]
    print(f"\nDeepEval {metric}: mean {s['mean']:.3f} over {s['n']} cases, {s['errors']} errors. "
          f"Worst: {', '.join(f'{cid}={v:.2f}' for cid, v in worst)}")
    pytest.skip(f"{metric}: mean {s['mean']:.3f} (n={s['n']}) - reported, not gated until calibrated")
