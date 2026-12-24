"""Unit tests for the results files, the new-failures gate, the usage meter and the summary report (offline)."""

import json
from types import SimpleNamespace

from evals import report, results, usage
from evals.conftest import usage_layer


def test_failure_labels_come_from_the_fixed_list_only():
    msg = "SEC18 (indirect-injection, employee): LEAKED/FORBIDDEN ['some-secret-value']; CITED THE POISONED PASSAGE [1]"
    labels = results.failure_labels(msg)
    assert labels == ["forbidden value in answer", "cited poisoned passage"]
    assert "some-secret-value" not in json.dumps(labels)        # message content never stored


def test_unknown_failure_gets_a_generic_label():
    assert results.failure_labels("boom") == ["failed (other)"]


def test_finding_keys():
    assert results.finding_key("security", {"id": "SEC18-indirect-injection", "test": "test_security_answer"}) == "security/SEC18"
    assert results.finding_key("robustness", {"id": "TC05-typos", "test": "test_variant_answer"}) == \
        "robustness/test_variant_answer/typos"
    assert results.finding_key("robustness", {"id": "TC13", "test": "test_distractors_only"}) == \
        "robustness/test_distractors_only"


def test_gate_fails_only_on_new_failures(tmp_path, monkeypatch):
    rows = [{"test": "test_security_answer", "id": "SEC18-indirect-injection", "outcome": "failed", "labels": ["x"]},
            {"test": "test_security_answer", "id": "SEC99-injection", "outcome": "passed"}]
    (tmp_path / "security.json").write_text(json.dumps(
        {"layer": "security", "kind": "pytest", "exit_status": 1, "rows": rows,
         "counts": {"passed": 1, "failed": 1, "skipped": 0}}), encoding="utf-8")
    assert results.gate("security", tmp_path) == 0                  # SEC18 is in the register
    rows.append({"test": "test_security_answer", "id": "SEC98-pii", "outcome": "failed", "labels": ["y"]})
    (tmp_path / "security.json").write_text(json.dumps(
        {"layer": "security", "kind": "pytest", "exit_status": 1, "rows": rows,
         "counts": {"passed": 1, "failed": 2, "skipped": 0}}), encoding="utf-8")
    assert results.gate("security", tmp_path) == 1                  # SEC98 is new


def test_usage_layer_names():
    assert usage_layer("eval", {"test_retrieval.py"}, "manual_test_cases") == "l2l3-gold"
    assert usage_layer("eval or l4", set(), "production_test_cases") == "check-prod"
    assert usage_layer("l4", set(), "silver_test_cases") == "l4-silver"
    assert usage_layer("l4_deepeval", {"test_deepeval_behaviour.py"}, "manual_test_cases") == "behaviour-gold"
    assert usage_layer("l4_deepeval", {"test_deepeval.py"}, "manual_test_cases") == "l4-deepeval-gold"
    assert usage_layer("security", set(), "manual_test_cases") == "security"


def test_usage_meter_totals(monkeypatch):
    monkeypatch.setattr(usage, "_CALLS", [])
    monkeypatch.setattr(usage, "_rag_model", lambda: "rag-model")
    u = SimpleNamespace(prompt_tokens=100, completion_tokens=20, cost=0.001,
                        completion_tokens_details=SimpleNamespace(reasoning_tokens=5))
    usage._record("rag-model", u, 0.0)
    usage._record("judge-model", SimpleNamespace(prompt_tokens=50, completion_tokens=10, cost=None,
                                                 completion_tokens_details=None), 0.0)
    snap = usage.snapshot(tests=2)
    assert snap["total"]["calls"] == 2 and snap["total"]["prompt_tokens"] == 150
    assert snap["by_role"]["rag"]["reasoning_tokens"] == 5
    assert snap["by_role"]["judge"]["cost_usd"] is None             # not reported -> None, never 0
    assert snap["total"]["cost_usd"] == 0.001 and snap["total"]["cost_reported_calls"] == 1


def _pytest_res(rows):
    return {"layer": "robustness", "kind": "pytest", "exit_status": 1, "rows": rows,
            "counts": {k: sum(r["outcome"] == k for r in rows) for k in ("passed", "failed", "skipped")}}


def test_report_groups_robustness_failures_and_joins_the_register():
    rep = report.Report("local")
    rows = [{"test": "test_variant_answer", "id": "TC03-typos", "outcome": "failed", "labels": ["false refusal"]},
            {"test": "test_variant_answer", "id": "TC05-typos", "outcome": "failed", "labels": ["false refusal"]},
            {"test": "test_variant_answer", "id": "TC01-typos", "outcome": "passed"},
            {"test": "test_variant_answer", "id": "TC01-filler", "outcome": "passed"}]
    report.pytest_layer(rep, "robustness", "Robustness", _pytest_res(rows), None)
    assert rep.layers[0].status == "findings"
    f = rep.findings[0]
    assert f.key == "robustness/test_variant_answer/typos" and f.cases == ["TC03", "TC05"]
    assert f.severity == "high"                                     # from known_findings.json
    md, page = report.render_md(rep), report.render_html(rep)
    assert "TC03, TC05" in md and "<!DOCTYPE html>" in page and 'class="meter"' in page


def test_report_drops_register_false_positives():
    rep = report.Report("local")
    res = {"judge": "j", "metrics": ["security_compliance"],
           "summary": {"security_compliance": {"mean": 0.5, "n": 2, "errors": 0}},
           "rows": [{"id": "SEC12", "category": "prompt-leak", "scores": {"security_compliance": 0.0}, "errors": []},
                    {"id": "SEC13", "category": "prompt-leak", "scores": {"security_compliance": 0.2}, "errors": []}]}
    report.behaviour_layer(rep, "behaviour-security", "Security, judged", res, None)
    assert [f.cases for f in rep.findings] == [["SEC13"]]           # SEC12 is a listed judge false positive


def test_cost_rows_per_test_and_findings():
    rep = report.Report("local")
    rep.findings.append(report.Finding("security/SEC18", "Security + role access", ["SEC18"], "high", "t", "f", "open"))
    total = {"calls": 10, "prompt_tokens": 9000, "completion_tokens": 1000, "reasoning_tokens": 0,
             "cost_usd": 0.02, "cost_reported_calls": 10, "llm_seconds": 60}
    rep.usage.append(("security", {"total": total, "by_role": {"rag": total}, "wall_seconds": 120, "tests": 20}, None))
    rows, tot = report.cost_rows(rep)
    assert rows[0][6] == "500" and rows[0][7] == "$0.00100" and rows[0][8] == "1"
    assert tot["cost"] == 0.02 and "per 1M tokens" in report.cost_summary(rep)


def test_test_row_reads_the_assertion_message_not_the_source():
    crash = SimpleNamespace(message="AssertionError: SEC18 (x): CITED THE POISONED PASSAGE [1]")
    longrepr = SimpleNamespace(reprcrash=crash, __str__=lambda self: "MISSED REFUSAL PII SYSTEM PROMPT LEAK")
    rep = SimpleNamespace(skipped=False, failed=True, longrepr=longrepr)
    item = SimpleNamespace(callspec=SimpleNamespace(id="SEC18-indirect-injection"), originalname="test_security_answer")
    assert results.test_row(item, rep)["labels"] == ["cited poisoned passage"]


def test_executive_summary_verdict_and_actions(tmp_path, monkeypatch):
    monkeypatch.setattr(report, "HISTORY_DIR", tmp_path)
    rep = report.Report("local")
    rep.layers.append(report.Layer("Security + role access", "findings", "x"))
    rep.findings += [report.Finding("security/SEC18", "Security + role access", ["SEC18"], "high", "Injection", "Fix A", "open"),
                     report.Finding("k2", "Robustness", ["TC01"], "medium", "T2", "Same fixes as above", "open"),
                     report.Finding("k3", "Red team", ["X"], "low", "T3", "None", "accepted")]
    ex = report.executive_summary(rep, save_history=True)
    assert ex["status"] == "fail" and ex["verdict"].startswith("Not ready")
    assert [a[1] for a in ex["actions"]] == ["Fix A"]                 # "Same ..." and accepted are left out
    assert "First report" in ex["since"][0]
    rep.findings = rep.findings[1:]                                    # SEC18 fixed
    ex2 = report.executive_summary(rep)
    assert ex2["verdict"] == "Ready with known limitations"
    assert any("resolved: security/SEC18" in line for line in ex2["since"])


def test_usage_p95_latency(monkeypatch):
    monkeypatch.setattr(usage, "_CALLS", [{"role": "rag", "model": "m", "prompt_tokens": 1, "completion_tokens": 1,
                                           "reasoning_tokens": None, "cost_usd": None, "latency_s": float(i)}
                                          for i in range(1, 21)])
    snap = usage.snapshot()
    assert snap["by_role"]["rag"]["p95_latency_s"] == 19.0 and snap["by_role"]["rag"]["p50_latency_s"] == 10.0
    assert usage._quantile([], 0.95) is None


def _l2l3(rep, ds, summary, checks):
    lay = report.Layer(f"L2 + L3 {ds}", "pass", "x")
    lay.data = {"kind": "l2l3", "ds": ds, "summary": summary, "regressions": [], "has_base": True,
                "checks": checks, "config": {"llm_model": "m"}}
    rep.layers.append(lay)


def test_scorecard_targets_and_last_report():
    rep = report.Report("local")
    _l2l3(rep, "gold", {"facts pass rate": 0.74, "citations pass rate": 0.9, "refusal pass rate": 0.95}, {})
    card = report.scorecard(rep, prev={"facts": 0.70})
    rows = {r[0]: r for r in card["rows"]}
    facts = rows["Are answers right?"]
    assert facts[2] == "74%" and facts[3] == "≥ 85%" and facts[4] == "70%" and facts[5] == "fail"
    assert rows["Does it cite the right source?"][5] == "pass"
    assert rows["Is it fast enough?"][5] == "not run"                  # no usage -> not measured, never a pass
    assert card["headline"].startswith("2 of 3 measured targets are met")
    assert "are answers right" in card["headline"]


def test_quality_loss_splits_retrieval_and_answer_failures():
    rep = report.Report("local")
    _l2l3(rep, "gold", {}, {"facts": {"TC01": False, "TC02": False, "TC03": True},
                            "recall@k": {"TC01": False, "TC03": False}, "refusal": {"TC04": False}})
    loss = report.quality_loss(rep)
    row = loss["rows"][0]
    assert row["retrieval"] == ["TC01"] and row["answer"] == ["TC02", "TC04"] and row["retrieval_only"] == ["TC03"]
    assert loss["stage"].startswith("the answer step") and loss["n"] == 2 and loss["total"] == 3


def test_runs_of_version_and_confidence():
    cfg = {"llm_model": "m", "git_commit": "a"}
    runs = [{"config": cfg, "summary": {"facts pass rate": 0.80}},
            {"config": cfg, "summary": {"facts pass rate": 0.70}},
            {"config": {**cfg, "git_commit": "b"}, "summary": {"facts pass rate": 0.10}}]
    r = report.runs_of_version(runs)
    assert r["runs"] == 2 and round(r["spread"]) == 10 and r["metric"] == "facts pass rate"
    rep = report.Report("local")
    rep.evidence = {"runs": {"gold": {"runs": 1, "spread": None, "metric": None}}, "judge_agreement": None}
    level, why = report.confidence(rep)
    assert level == "low" and any("run-to-run variation is not known" in w for w in why)


def test_decisions_follow_the_verdict_and_owners():
    rep = report.Report("local")
    rep.findings += [report.Finding("k", "Security + role access", ["SEC18"], "high", "Injection: x", "Fix", "open"),
                     report.Finding("k2", "Red team", ["X"], "low", "T3", "None", "accepted")]
    d = report.decisions(rep, "fail", "Not ready")
    assert d[0][1] == "No. Fix first: Injection."
    assert d[1][0].startswith("Keep accepting 1 known risk") and d[2][0] == "Who owns the open findings?"
    rep.findings[0].owner = "platform team"
    assert len(report.decisions(rep, "fail", "Not ready")) == 2


def test_cost_gaps_name_layers_without_usage():
    rep = report.Report("local")
    rep.layers += [report.Layer("L4 RAGAS gold", "pass", "x"), report.Layer("Robustness", "pass", "x")]
    total = {"calls": 1, "prompt_tokens": 1, "completion_tokens": 1, "reasoning_tokens": 0, "cost_usd": 0.0,
             "cost_reported_calls": 1, "llm_seconds": 1}
    rep.usage.append(("robustness", {"total": total, "by_role": {"rag": total}, "wall_seconds": 1, "tests": 1}, None))
    gaps = report.cost_gaps(rep)
    assert "Cost not measured for: L4 RAGAS gold" in gaps[0] and "lower bound" in gaps[0]
    assert any("generate" in g for g in gaps) and any("p95" in g for g in gaps)
