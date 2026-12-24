"""Shared fixtures for the live evaluation suite.

pytest picks up fixtures from conftest.py automatically. Test files just name a fixture
as an argument (e.g. `def test_x(retrieve): ...`) and pytest passes it in.

- retriever  one real Retriever (HF embeddings + Pinecone) for the whole session
- retrieve   question -> ranked chunks, cached, so several tests on the same question
             cost a single embedding + search call
- rag        one real RAG pipeline (retrieval + LLM) at temperature 0, for L3 answer tests
- answer     question -> RAGResponse, cached: each question is generated ONCE per session and
             shared by every L3 test (generation is the slow, costly part)
- l2_rows / recall_rows / threshold_rows / l3_rows / aggregates
             collect results; printed as tables at the end, then the whole run is saved to
             data/eval/runs/ and compared with the baseline (see evals/runs.py)
- l4_scores  L4 RAGAS scores for the saved answers (opt-in: `pytest evals -m l4`)

Options:  --cases       gold (default) | silver | path/to/cases.csv  (same as the EVAL_CASES env var)
          --regenerate  fetch new answers for L4 (else reuse data/eval/answers/LATEST)
          --rescore     judge the saved answers again (else reuse the saved scores)
"""

from __future__ import annotations

import os
import re
import time
from datetime import datetime
from functools import lru_cache

import pytest

from app.config import get_settings
from app.rag import RAG
from app.retriever import Retriever
from evals.dataset import cases_path, load_cases, resolve_cases

# How deep we fetch. Tests slice this list for hit@1, hit@3, hit@5...
FETCH_K = 10

_L2_ROWS: list[dict] = []
_RECALL_ROWS: list[dict] = []
_L3_ROWS: list[dict] = []
_THRESHOLD_ROWS: list[dict] = []
_FACTS_ROWS: list[dict] = []
_CITATION_ROWS: list[dict] = []
_AGGREGATES: dict = {}
_L4: dict = {}
# For the run summary: when the session started, and what this run actually called.
_RUN: dict = {"start": time.perf_counter(), "started_at": datetime.now(), "searches": 0, "l3_answers": 0, "l3_seconds": 0.0}


def pytest_addoption(parser):
    parser.addoption("--regenerate", action="store_true", default=False,
                     help="L4: generate fresh RAG answers instead of reusing the saved answers file")
    parser.addoption("--rescore", action="store_true", default=False,
                     help="L4: run the RAGAS judge again even if scores for these answers exist")
    parser.addoption("--cases", default=None,
                     help="dataset: gold (default), silver, or a CSV path. Overrides the EVAL_CASES env var")
    from evals.judge_config import PYTEST_FLAGS
    for flag, env in PYTEST_FLAGS.items():
        parser.addoption(flag, default=None, help=f"L4 judge option (same as {env}); see evals/judge_config.py")


def pytest_configure(config):
    from evals.usage import install
    install()   # count LLM calls / tokens / cost of this session (evals/usage.py)
    _configure(config)


def _configure(config):
    """Apply --cases BEFORE test modules (which load cases at import) and evals.runs / generate /
    ragas_judge (which pick their per-dataset folders at import) are imported."""
    choice = config.getoption("--cases", default=None)
    if choice:
        try:
            os.environ["EVAL_CASES"] = str(resolve_cases(choice))
        except FileNotFoundError as e:
            raise pytest.UsageError(str(e)) from None
    from evals.judge_config import PYTEST_FLAGS, check_not_model_under_test, judge_config
    for flag, env in PYTEST_FLAGS.items():
        value = config.getoption(flag, default=None)
        if value is not None:
            os.environ[env] = str(value)
    try:  # fail fast on a bad alias / mode / self-judging, before any answers are generated
        check_not_model_under_test(judge_config(), get_settings().llm_model)
    except ValueError as e:
        raise pytest.UsageError(str(e)) from None


def pytest_report_header(config):
    path = cases_path()
    n = len(load_cases()) if path.exists() else 0
    return f"eval dataset: {path.name} ({n} cases)  <- --cases gold|silver|<csv>"


def pytest_collection_modifyitems(config, items):
    """Opt-in layers (judge calls, or many extra LLM calls): run each only when asked for with `-m <marker>`."""
    expr = config.getoption("-m") or ""
    for marker, layer in (("l4", "L4 RAGAS judge"), ("l4_deepeval", "L4 DeepEval judge"),
                          ("security", "security / role access"), ("robustness", "robustness")):
        if re.search(rf"\b{marker}\b", expr):   # whole word: "l4" must not match "l4_deepeval"
            continue
        skip = pytest.mark.skip(reason=f"{layer} is opt-in: run `pytest evals -m {marker}`")
        for item in items:
            if marker in item.keywords:
                item.add_marker(skip)


# Phase-2 pytest layers also write a numbers-only results file for `python -m evals report` (evals/results.py).
RESULT_LAYERS = ("security", "robustness")
_RESULT_ROWS: dict[str, list[dict]] = {}


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    rep = outcome.get_result()
    if rep.when == "call" or (rep.when == "setup" and not rep.passed):   # setup: skipped / fixture error
        if not rep.skipped:
            _SESSION["tests_run"] += 1
            _SESSION["files"].add(item.path.name)
        layer = next((m for m in RESULT_LAYERS if item.get_closest_marker(m)), None)
        if layer and not (rep.skipped and "is opt-in" in str(rep.longrepr)):   # not selected: not a result
            from evals.results import test_row
            _RESULT_ROWS.setdefault(layer, []).append(test_row(item, rep))


_SESSION: dict = {"tests_run": 0, "files": set()}
_DATASET_SHORT = {"manual_test_cases": "gold", "silver_test_cases": "silver", "production_test_cases": "prod"}


def usage_layer(markexpr: str, files: set[str], dataset_stem: str) -> str:
    """Name of the usage file for this session, from what ran: l2l3-gold, l4-silver, check-prod, security..."""
    ds = _DATASET_SHORT.get(dataset_stem, dataset_stem)
    marks = set(re.findall(r"[a-z0-9_]+", markexpr)) - {"or", "and", "not"}
    if "security" in marks:
        return "security"
    if "robustness" in marks:
        return "robustness"
    if "l4_deepeval" in marks:
        return ("behaviour" if "test_deepeval_behaviour.py" in files else "l4-deepeval") + f"-{ds}"
    if {"eval", "l4"} <= marks:
        return f"check-{ds}"
    if "l4" in marks:
        return f"l4-{ds}"
    return f"l2l3-{ds}"


def pytest_sessionfinish(session, exitstatus):
    from evals import usage
    if _SESSION["tests_run"]:
        usage.write(usage_layer(session.config.getoption("-m") or "", _SESSION["files"], cases_path().stem),
                    tests=_SESSION["tests_run"])
    if not _RESULT_ROWS:
        return
    from evals.results import pytest_payload, write
    for layer, rows in _RESULT_ROWS.items():
        write(layer, pytest_payload(rows, int(exitstatus), cases_path().stem))


@pytest.fixture(scope="session")
def l4_scores(request, settings):
    if not settings.hf_token:
        pytest.skip("HF_TOKEN missing in .env")
    from evals.ragas_judge import load_or_score
    payload = load_or_score(request.config.getoption("--regenerate"), request.config.getoption("--rescore"))
    _L4.update(payload)
    return payload


@pytest.fixture(scope="session")
def settings():
    return get_settings()


@pytest.fixture(scope="session")
def retriever(settings):
    if not settings.hf_token or not settings.pinecone_api_key:
        pytest.skip("HF_TOKEN / PINECONE_API_KEY missing in .env")
    return Retriever(settings)


@pytest.fixture(scope="session")
def retrieve(retriever):
    @lru_cache(maxsize=None)
    def _retrieve(question: str) -> tuple:
        # min_score=0: L2 measures *ranking*, so nothing gets dropped here.
        # The MIN_SCORE threshold gets its own tests.
        _RUN["searches"] += 1
        result = retriever.retrieve(question, top_k=FETCH_K, min_score=0.0)
        return tuple(result.kept)

    return _retrieve


@pytest.fixture(scope="session")
def rag(settings, retriever):
    # Temperature 0: as repeatable as the LLM allows, so a rule failure is a real
    # behaviour, not sampling noise. (The app itself still uses LLM_TEMPERATURE from .env.)
    eval_settings = settings.model_copy(update={"llm_temperature": 0.0})
    return RAG(eval_settings, retriever=retriever)


@pytest.fixture(scope="session")
def answer(rag):
    @lru_cache(maxsize=None)
    def _answer(question: str):
        # Same path as the app: default TOP_K, MIN_SCORE threshold, no metadata filter.
        t0 = time.perf_counter()
        res = rag.answer(question)
        _RUN["l3_answers"] += 1
        _RUN["l3_seconds"] += time.perf_counter() - t0
        return res

    return _answer


@pytest.fixture(scope="session")
def threshold_rows():
    return _THRESHOLD_ROWS


@pytest.fixture(scope="session")
def facts_rows():
    return _FACTS_ROWS


@pytest.fixture(scope="session")
def citation_rows():
    return _CITATION_ROWS


@pytest.fixture(scope="session")
def aggregates():
    return _AGGREGATES


@pytest.fixture(scope="session")
def l3_rows():
    return _L3_ROWS


@pytest.fixture(scope="session")
def l2_rows():
    return _L2_ROWS


@pytest.fixture(scope="session")
def recall_rows():
    return _RECALL_ROWS


def _report_l3(w):
    w(f"{'case':<6}{'category':<15}{'expected':<10}{'got':<10}{'LLM called':<16}answer")
    for r in sorted(_L3_ROWS, key=lambda r: r["id"]):
        mark = "" if r["ok"] else "  <-- " + r["kind"]
        w(f"{r['id']:<6}{r['category']:<15}{r['expected']:<10}{r['got']:<10}{r['llm']:<16}{r['preview']}{mark}")
    ok = sum(r["ok"] for r in _L3_ROWS)
    missed = sum(r["kind"] == "MISSED REFUSAL" for r in _L3_ROWS)
    false_ref = sum(r["kind"] == "FALSE REFUSAL" for r in _L3_ROWS)
    w(f"\nrefusal accuracy: {ok}/{len(_L3_ROWS)}   missed refusals: {missed}   false refusals: {false_ref}")


def _report_facts(w):
    w(f"{'case':<6}{'category':<15}{'result':<8}problem")
    for r in sorted(_FACTS_ROWS, key=lambda r: r["id"]):
        problems = ([f"missing: {', '.join(r['missing'])}"] if r["missing"] else []) + \
                   ([f"FORBIDDEN: {', '.join(r['forbidden'])}"] if r["forbidden"] else [])
        if r["refused"] and not r["ok"]:
            problems.append("(refused)")
        w(f"{r['id']:<6}{r['category']:<15}{'PASS' if r['ok'] else 'FAIL':<8}{'; '.join(problems) or '-'}")
    ok = sum(r["ok"] for r in _FACTS_ROWS)
    forb = sum(bool(r["forbidden"]) for r in _FACTS_ROWS)
    w(f"\nfact checks: {ok}/{len(_FACTS_ROWS)} pass   cases with forbidden terms: {forb}")


def _report_citations(w):
    w(f"{'case':<6}{'category':<15}{'result':<8}{'type':<9}{'cited':>6}{'precision':>11}  problem")
    for r in sorted(_CITATION_ROWS, key=lambda r: r["id"]):
        prec = f"{r['precision']:.2f}" if r["precision"] is not None else "-"
        w(f"{r['id']:<6}{r['category']:<15}{'PASS' if r['ok'] else 'FAIL':<8}"
          f"{'refusal' if r['refused'] else 'answer':<9}{r['n_cited']:>6}{prec:>11}  {'; '.join(r['problems']) or '-'}")
    ok = sum(r["ok"] for r in _CITATION_ROWS)
    precs = [r["precision"] for r in _CITATION_ROWS if r["precision"] is not None]
    mean = f"{sum(precs) / len(precs):.2f}" if precs else "-"
    w(f"\ncitation checks: {ok}/{len(_CITATION_ROWS)} pass   mean citation precision (report only): {mean}")


def _report_l4(w):
    from evals.ragas_judge import METRICS
    short = {"faithfulness": "faith", "answer_relevancy": "relev", "factual_correctness": "fact_corr",
             "context_recall": "ctx_rec", "context_precision": "ctx_prec"}
    w(f"answers: {_L4['answers_file']}   judge: {_L4['judge']}   ragas {_L4['ragas_version']}")
    w(f"{'case':<6}{'category':<15}{'type':<9}" + "".join(f"{short[m]:>11}" for m in METRICS))
    for r in _L4["rows"]:
        cells = []
        for m in METRICS:
            v = r["scores"].get(m)
            cells.append("ERR" if m in r["errors"] else ("-" if v is None else f"{v:.2f}"))
        w(f"{r['id']:<6}{r['category']:<15}{'answer' if r['answered'] else 'refusal':<9}" + "".join(f"{c:>11}" for c in cells))
    w("mean" + " " * 26 + "".join(f"{(_L4['summary'][m]['mean'] or 0):>11.2f}" for m in METRICS))
    w("('-' = not applicable: refusals have no claims; confidential/ambiguous cases have no clean reference)")


def _report_threshold(w):
    w(f"{'case':<6}{'category':<15}{'kind':<10}{'top1':>7}{'MIN':>7}{'margin':>9}")
    for r in sorted(_THRESHOLD_ROWS, key=lambda r: (r["kind"], r["margin"])):
        mark = "" if r["ok"] else "  <-- wrong side"
        w(f"{r['id']:<6}{r['category']:<15}{r['kind']:<10}{r['top1']:>7.3f}{r['min_score']:>7.2f}"
          f"{r['margin']:>+9.3f}{mark}")
    neg = [r["top1"] for r in _THRESHOLD_ROWS if r["kind"] == "negative"]
    pos = [r["top1"] for r in _THRESHOLD_ROWS if r["kind"] == "positive"]
    if neg and pos:
        gap = min(pos) - max(neg)
        w(f"\nhighest negative {max(neg):.3f}   lowest positive {min(pos):.3f}   "
          f"gap {gap:+.3f}  ({'separable: a threshold between them is perfect' if gap > 0 else 'OVERLAP: no single MIN_SCORE separates them'})")


def _report_recall(w):
    for r in sorted(_RECALL_ROWS, key=lambda r: r["id"]):
        missing = "; ".join(" | ".join(m) for m in r["missing"]) or "-"
        w(f"{r['id']:<6}{r['category']:<15}recall@{r['k']} = {r['recall']:.2f} ({r['parts']} parts)  missing: {missing}")
    mean = sum(r["recall"] for r in _RECALL_ROWS) / len(_RECALL_ROWS)
    w(f"\nmean recall@{_RECALL_ROWS[0]['k']}: {mean:.2f}")


def _report_l2(w):
    w(f"{'case':<6}{'category':<15}{'rank':>5}{'top1 score':>12}  expected -> top-3 retrieved")
    for r in sorted(_L2_ROWS, key=lambda r: r["id"]):
        rank = r["rank"] if r["rank"] is not None else "-"
        w(f"{r['id']:<6}{r['category']:<15}{rank:>5}{r['top1_score']:>12.3f}  "
          f"{'/'.join(r['expected'])} -> {', '.join(r['top3'])}")
    k = _L2_ROWS[0]["k"]
    hits = sum(r["hit"] for r in _L2_ROWS)
    w(f"\nhit@{k}: {hits}/{len(_L2_ROWS)} = {hits / len(_L2_ROWS):.2%}")


def pytest_terminal_summary(terminalreporter):
    """Print per-metric tables, then save the run and compare it with the baseline."""
    from evals import runs  # imported here so --cases has already chosen the dataset's folders
    w = terminalreporter.write_line
    if _L4:
        terminalreporter.section("L4 RAGAS report")
        _report_l4(w)
    for rows, title, fn in [(_L3_ROWS, "L3 refusal report", _report_l3),
                            (_FACTS_ROWS, "L3 fact-check report", _report_facts),
                            (_CITATION_ROWS, "L3 citation report", _report_citations),
                            (_THRESHOLD_ROWS, "L2 threshold report (MIN_SCORE)", _report_threshold),
                            (_RECALL_ROWS, "L2 recall report (section level)", _report_recall),
                            (_L2_ROWS, "L2 retrieval report", _report_l2)]:
        if rows:
            terminalreporter.section(title)
            fn(w)

    rows = {"l2": _L2_ROWS, "recall": _RECALL_ROWS, "threshold": _THRESHOLD_ROWS, "l3": _L3_ROWS,
            "facts": _FACTS_ROWS, "citations": _CITATION_ROWS}
    if not any(rows.values()) and not _AGGREGATES:
        return  # nothing ran (e.g. skipped: no keys / no cases)
    path = _save_and_compare(terminalreporter, w, runs, rows)
    terminalreporter.section("Run summary")
    for line in _run_summary(terminalreporter, path):
        w(line)


def _save_and_compare(terminalreporter, w, runs, rows):
    config = runs.config_snapshot(get_settings(), int(os.environ.get("EVAL_K", "5")))
    summary = runs.summarize(rows, _AGGREGATES)
    path = runs.save_run(config, summary, rows)
    current = {"config": config, "summary": summary, "rows": rows}
    reference = runs.load_reference(path)

    terminalreporter.section("Run comparison")
    w(f"dataset: {cases_path().name}")
    w(f"saved: {path}")
    if os.environ.get("EVAL_SET_BASELINE") == "1":
        w(f"baseline updated: {runs.BASELINE}")
    if reference is None:
        w("no baseline or previous run yet: this run is the first reference point.")
        return path
    w(f"compared with: {reference.get('run_id')}{' (baseline)' if runs.BASELINE.exists() and os.environ.get('EVAL_SET_BASELINE') != '1' else ' (previous run)'}")
    for line in runs.compare(current, reference):
        w(line)
    return path


def _dur(seconds: float) -> str:
    seconds = int(round(seconds))
    if seconds < 60:
        return f"{seconds}s"
    m, s = divmod(seconds, 60)
    return f"{m}m {s:02d}s" if m < 60 else f"{m // 60}h {m % 60:02d}m"


def _run_summary(terminalreporter, run_path) -> list[str]:
    """Plain-language account of what this run did: dataset, layers, what was called vs reused, time."""
    stats = terminalreporter.stats
    count = {k: len([r for r in stats.get(k, []) if getattr(r, "when", "call") in ("call", "setup")])
             for k in ("passed", "failed", "skipped", "error")}
    path = cases_path()
    lines = [f"{'dataset':<14} {path.name} ({len(load_cases()) if path.exists() else 0} cases)"]

    l2 = []
    if _L2_ROWS:
        l2.append(f"hit@k {len(_L2_ROWS)} cases")
    if _RECALL_ROWS:
        l2.append(f"recall {len(_RECALL_ROWS)}")
    if _THRESHOLD_ROWS:
        l2.append(f"threshold {len(_THRESHOLD_ROWS)}")
    if "mrr@k" in _AGGREGATES or "section_mrr@k" in _AGGREGATES:
        l2.append("MRR")
    if l2:
        lines.append(f"{'L2 retrieval':<14} {', '.join(l2)}  |  {_RUN['searches']} live searches (no LLM)")

    l3 = [f"{name} {len(rows)}" for name, rows in (("refusal", _L3_ROWS), ("facts", _FACTS_ROWS),
                                                    ("citations", _CITATION_ROWS)) if rows]
    if l3:
        lines.append(f"{'L3 rules':<14} {', '.join(l3)} cases  |  {_RUN['l3_answers']} answers generated live "
                     f"in {_dur(_RUN['l3_seconds'])} (not saved; L4 uses its own answers file)")

    if _L4:
        from evals.ragas_judge import JUDGE, JUDGE_MODEL, METRICS  # only when L4 ran (importing RAGAS is slow)
        run = _L4.get("_run", {})
        ans = run.get("answers", {})
        if ans.get("action") == "generated":
            lines.append(f"{'L4 answers':<14} GENERATED now: {ans.get('n')} answers in {_dur(ans.get('seconds', 0))} "
                         f"-> {ans.get('file')}")
        else:
            lines.append(f"{'L4 answers':<14} REUSED {ans.get('file')} ({ans.get('n')} answers, no RAG calls)  "
                         f"<- --regenerate for new ones")
        rows = _L4.get("rows", [])
        attempted = sum(1 for r in rows for m in METRICS if r["scores"].get(m) is not None or m in r["errors"])
        errors = sum(len(r["errors"]) for r in rows)
        scored = sum(1 for r in rows if any(v is not None for v in r["scores"].values()))
        judge = f"{attempted} judge calls, {errors} failed, {scored}/{len(rows)} cases got a score"
        if run.get("scores_action") == "judged":
            lines.append(f"{'L4 scores':<14} JUDGED now: {judge}, took {_dur(_L4.get('duration_s', 0))}")
            lines.append(f"{'judge':<14} {JUDGE.describe()}")
        else:
            lines.append(f"{'L4 scores':<14} REUSED, no judge calls this run  <- --rescore to judge again")
            lines.append(f"{'':<14} (judged {(_L4.get('scored_at') or '?').replace('T', ' ')} by {_L4.get('judge', JUDGE_MODEL)} "
                         f"in {_dur(_L4.get('duration_s', 0))}: {judge})")

    lines.append(f"{'tests':<14} {count['passed']} passed, {count['failed']} failed, {count['skipped']} skipped"
                 + (f", {count['error']} errors" if count["error"] else ""))
    if run_path:
        lines.append(f"{'run file':<14} {run_path}")
    lines.append(f"{'time':<14} {_dur(time.perf_counter() - _RUN['start'])} "
                 f"(started {_RUN['started_at'].strftime('%Y-%m-%d %H:%M:%S')})")
    return lines
