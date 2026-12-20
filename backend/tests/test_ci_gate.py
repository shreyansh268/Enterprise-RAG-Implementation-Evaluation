"""Unit tests for the CI regression gate (evals/ci_gate.py), offline."""

import copy

from evals.ci_gate import compare, snapshot
from evals.runs import summarize


def _run(l2_hits, refusal_ok, aggregates=None):
    rows = {
        "l2": [{"id": f"TC{i:02d}", "hit": h} for i, h in enumerate(l2_hits, 1)],
        "l3": [{"id": f"TC{i:02d}", "ok": ok, "preview": "secret answer"} for i, ok in enumerate(refusal_ok, 1)],
        "facts": [], "citations": [], "recall": [], "threshold": [],
    }
    agg = aggregates or {"mrr@k": 0.9}
    return {"run_id": "run_x", "created": "now", "config": {"llm_model": "m", "git_commit": "abc"},
            "summary": summarize(rows, agg), "rows": rows}


BASE = _run([True] * 10, [True] * 20 + [False] * 2)


def test_snapshot_keeps_no_case_content():
    snap = snapshot(BASE)
    assert "rows" not in snap
    assert "secret answer" not in str(snap)
    assert snap["checks"]["hit@k"]["TC01"] is True


def test_same_run_passes():
    _, regressions, _ = compare(BASE, snapshot(BASE))
    assert regressions == []


def test_any_l2_case_regression_fails():
    cur = _run([False] + [True] * 9, [True] * 20 + [False] * 2)
    _, regressions, _ = compare(cur, snapshot(BASE))
    assert any("TC01 hit@k" in r for r in regressions)


def test_one_l3_flip_is_tolerated_two_are_not():
    one = _run([True] * 10, [False] + [True] * 19 + [False] * 2)
    assert compare(one, snapshot(BASE))[1] == []
    two = _run([True] * 10, [False, False] + [True] * 18 + [False] * 2)
    assert any("refusal pass rate" in r for r in compare(two, snapshot(BASE))[1])


def test_l2_metric_drop_fails():
    cur = _run([True] * 10, [True] * 20 + [False] * 2, {"mrr@k": 0.85})
    assert any("mrr@k" in r for r in compare(cur, snapshot(BASE))[1])


def test_missing_layer_fails():
    cur = copy.deepcopy(BASE)
    cur["rows"]["l3"] = []
    cur["summary"].pop("refusal pass rate")
    _, regressions, _ = compare(cur, snapshot(BASE))
    assert any("refusal" in r for r in regressions)


def test_config_change_is_a_note_not_a_failure():
    cur = copy.deepcopy(BASE)
    cur["config"]["llm_model"] = "other"
    _, regressions, notes = compare(cur, snapshot(BASE))
    assert regressions == [] and any("llm_model" in n for n in notes)
