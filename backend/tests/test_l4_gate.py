"""Unit tests for the L4 CI regression gate (evals/l4_gate.py), offline."""

import copy

from evals.l4_gate import METRICS, compare, snapshot

JUDGE = {"model": "Qwen/Qwen2.5-72B-Instruct", "provider": None, "temperature": 0.0, "max_tokens": 4096,
         "mode": "json", "timeout_s": 180, "concurrency": 4, "route": "Qwen/Qwen2.5-72B-Instruct"}


def _scores(values: dict[str, float], n_cases=10, errors=None, judge=JUDGE):
    """Every case gets the same score per metric, so the mean equals the value given."""
    errors = errors or {}
    rows = [{"id": f"TC{i:02d}", "category": "fact", "answered": True,
             "scores": {m: (None if m in errors.get(f"TC{i:02d}", {}) else values[m]) for m in METRICS},
             "errors": errors.get(f"TC{i:02d}", {})} for i in range(1, n_cases + 1)]
    summary = {}
    for m in METRICS:
        vals = [r["scores"][m] for r in rows if r["scores"][m] is not None]
        summary[m] = {"mean": sum(vals) / len(vals) if vals else None, "n": len(vals),
                      "errors": sum(m in r["errors"] for r in rows)}
    return {"answers_file": "answers_x.jsonl", "scored_at": "now", "judge_config": judge, "ragas_version": "0.4.4",
            "duration_s": 60, "rows": rows, "summary": summary}


GOOD = {"faithfulness": 0.95, "answer_relevancy": 0.80, "factual_correctness": 0.60,
        "context_recall": 0.90, "context_precision": 0.85}
BASE = snapshot(_scores(GOOD))


def _gate(values=GOOD, **kw):
    return compare(snapshot(_scores(values, **kw)), BASE)[1]


def test_snapshot_keeps_no_error_text():
    snap = snapshot(_scores(GOOD, errors={"TC01": {"faithfulness": "judge said: secret fact"}}))
    assert "secret fact" not in str(snap)
    assert snap["errors"] == {"TC01": ["faithfulness"]}


def test_same_scores_pass():
    assert _gate() == []


def test_drop_within_tolerance_passes():
    assert _gate({**GOOD, "faithfulness": 0.91, "context_precision": 0.78}) == []


def test_drop_beyond_tolerance_fails():
    regressions = _gate({**GOOD, "faithfulness": 0.85})
    assert any("faithfulness" in r for r in regressions)


def test_factual_correctness_is_report_only():
    assert _gate({**GOOD, "factual_correctness": 0.10}) == []


def test_different_judge_is_not_comparable():
    other = {**JUDGE, "model": "meta-llama/Llama-3.3-70B-Instruct"}
    assert any("judge differs" in r for r in _gate(judge=other))


def test_unreliable_judge_fails():
    errors = {f"TC{i:02d}": {"faithfulness": "x", "answer_relevancy": "x"} for i in range(1, 4)}
    assert any("unreliable" in r for r in _gate(errors=errors))   # 6 of 50 calls = 12%
