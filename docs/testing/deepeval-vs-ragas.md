# DeepEval vs RAGAS: how they differ, and how to use them together

Written for engineers and testers working on the L4 (LLM-judge) layer of this repo.
- Versions compared: **RAGAS 0.4.4** and **DeepEval 4.3.7**.
- Observations come from running both on the **same 25 gold answers with the same judge** (Qwen2.5-72B). See [automation-l4-deepeval.md](automation-l4-deepeval.md) for that setup.
- The algorithm descriptions were checked against the installed source code. Where a behaviour is a default that can be changed, that's said.

---

## 1. Summary

| | RAGAS | DeepEval |
|---|---|---|
| What it is | a library of RAG metrics | a testing framework: metrics plus a pytest-style runner, plus a hosted platform (optional) |
| Best at | **RAG retrieval and grounding metrics** with strict definitions | **custom criteria (GEval)**, **readable reasons**, safety metrics, test ergonomics |
| Weakest at | no explanations; standard `evaluate()` penalises refusals; noisy answer relevancy | **lenient faithfulness by default**; bad judge replies can become silent 0.00 scores; no JSON retry for custom judges; heavy dependencies and telemetry on by default |
| In this repo | the gated L4 layer (CI) | the second-opinion layer: `python -m evals l4-deepeval` |

**The best combination for this project:**
1. **Rule-based checks first (L2/L3).** They're exact and free.
2. **RAGAS for the gated grounding and retrieval metrics.** That's faithfulness, context recall and context precision.
3. **DeepEval GEval for criteria RAGAS can't express,** such as correctness against a reference, refusal quality, and policy wording. Use it as a second opinion that explains its score.

Gate only on a metric that agrees with the manual verdicts, whichever framework it comes from.

---

## 2. How the metrics work

Both frameworks use the same basic pattern: an LLM judge breaks text into small pieces (claims or statements), judges each piece, and the score is a fraction. The **details** decide what they catch.

### Faithfulness: is every claim in the answer backed by the retrieved passages?

| | RAGAS | DeepEval |
|---|---|---|
| Steps | 1. split the answer into statements. 2. for each one, is it **supported** by the passages? | 1. extract "truths" from the passages. 2. extract claims from the answer. 3. for each claim: yes / **no = directly contradicts** / borderline = not backed up |
| Score | supported ÷ all statements | (yes + borderline) ÷ all claims, **by default** |
| A claim the docs don't mention | **counts against** | **counts as faithful**, unless `penalize_ambiguous_claims=True` |

**Why it matters:** the hallucination this suite cares most about is a *plausible extra claim the docs don't state*. In finding F14, TC02's answer said sick leave "expires at the end of the calendar year", which isn't in the docs. RAGAS penalises that. **DeepEval with default settings doesn't**, because nothing in the passages contradicts it. If you use DeepEval for grounding, set `FaithfulnessMetric(penalize_ambiguous_claims=True)`. The DeepEval layer here currently uses the default; see §7.

### Answer relevancy: does the answer address the question?

| | RAGAS | DeepEval |
|---|---|---|
| Steps | 1. the judge writes questions the answer would answer (3 by default). 2. **embed** them and the real question. 3. cosine similarity | 1. split the answer into statements. 2. label each relevant / irrelevant / borderline |
| Score | mean similarity. A "noncommittal" answer scores **0** | (yes + borderline) ÷ all statements |
| Depends on | the judge **and the embedding model** (here BGE, whose scores bunch up between 0.5 and 1.0) | the judge only |

Observed: TC18 is a partial answer that repeats "I couldn't find this…". RAGAS scored it **0.00** (flagged as noncommittal). DeepEval scored it **0.83** and explained that the repetition added nothing. On average DeepEval scored 0.91 against RAGAS's 0.81, and the two were within 0.2 of each other on only 61% of cases.

### Correctness against a reference: does the answer contain the expected facts?

| | RAGAS `FactualCorrectness` | DeepEval |
|---|---|---|
| Built in? | yes | **no**. Use **GEval**, a metric you define in plain English. |
| Steps | split the answer and the reference into claims, then check each in the other direction. Modes: precision, **recall** (used here) or F1 | the judge follows your written evaluation steps and returns a score from 0 to 10 plus a reason |
| Score | recall: reference claims found in the answer ÷ all reference claims | score ÷ 10 |
| Sensitive to | **how the reference is worded**: extra facts or fragments without a subject cause false failures | how the **steps** are written. Less brittle to wording, but less exact. |

Observed (with the rewritten references, at a 0.7 pass mark): DeepEval agreed with the manual verdicts on **8/10**. RAGAS agreed on 5/10, but that was on the **old** references, so rescore it before comparing.

### Context recall: did retrieval bring back what the reference answer needs?

Both work the same way: split the **reference** into sentences or claims, check whether each can be attributed to the retrieved passages, and score the attributable share. Observed: they agree closely (0.89 and 0.92, 94% of cases within 0.2). The rule-based L2 recall is still the more reliable check here.

### Context precision: are the relevant passages ranked near the top?

Both judge each passage relevant or not and compute a rank-weighted precision: relevant passages near the top score higher. One difference matters: **if the judge returns no verdicts, DeepEval scores 0**. It does that silently: on TC12 it reported 0.00 and a reason claiming there were no passages, although there were 5. Our layer now records this as an error (`verdict count ≠ passage count`).

### Metrics only one side has

| Need | RAGAS | DeepEval |
|---|---|---|
| Custom criteria in plain English | (write a metric class) | **GEval**, and **DAG** (a fixed decision tree of judge questions) |
| Safety | — | Bias, Toxicity, **PII leakage**, plus a red-teaming module |
| Hallucination against a known-correct context | (faithfulness) | HallucinationMetric (uses `context`, not `retrieval_context`) |
| Robustness to irrelevant passages | **NoiseSensitivity** | — |
| Non-LLM text metrics (BLEU, ROUGE, string similarity) | **yes** | limited |
| Test-set generation | TestsetGenerator | Synthesizer |
| Multi-turn / agents | some | **broad** (conversational, tool-use and trace metrics) |

---

## 3. Advantages of each

**RAGAS:**
- **Strict, well-defined RAG metrics.** Faithfulness counts an unsupported claim as a failure.
- **A small, focused library.** Easy to call metric by metric (`metric.ascore(...)`), which is how this repo applies its own rules for which cases each metric scores.
- **Robust against bad judge JSON.** It goes through `instructor`, which retries on schema errors.
- **Faster here:** 6.6 min against 9.2 for the same 25 answers. It makes fewer judge calls per metric.

**DeepEval:**
- **A reason for every score.** That makes calibration and debugging much faster: you can see *why* TC05 passes.
- **GEval:** a new metric in a few lines of English (refusal quality, tone, policy wording), which RAGAS can't do without code.
- **Testing ergonomics:** `LLMTestCase` plus `assert_test` inside pytest, with thresholds on each metric.
- **Coverage beyond RAG:** safety, PII, red teaming, conversations, agents.

**The costs of DeepEval, seen here:**
- Telemetry is **on by default**: set `DEEPEVAL_TELEMETRY_OPT_OUT=1`.
- It installs a pytest plugin into every test run (filtered in `pytest.ini`).
- It pins `click<8.4`, which conflicts with `huggingface-hub`. That's why it lives in `requirements-deepeval.txt`.
- No retry on bad JSON from a custom judge: we added one.
- Failures can become silent 0.00 scores.

---

## 4. What the side-by-side run showed

Same answers, same judge, cases scored by both. MAD = mean absolute difference per case.

| metric | RAGAS | DeepEval | MAD | within 0.2 | same pass/fail at 0.7 |
|---|---|---|---|---|---|
| faithfulness | 0.99 | 1.00 | 0.01 | 100% | 100% |
| answer_relevancy | 0.81 | 0.91 | 0.20 | 61% | 72% |
| factual_correctness* | 0.59 | 0.82 | 0.38 | 38% | 38% |
| context_recall* | 0.89 | 0.92 | 0.03 | 94% | 94% |
| context_precision* | 0.87 | 0.79 | 0.10 | 89% | 89% |

\* RAGAS scored with the old reference answers. Rerun `python -m evals l4 --rescore`, then `python -m evals compare-frameworks`.

**How to read this:**
- **The two agree where the definitions agree** (context recall, and faithfulness on these answers).
- **They diverge where the algorithms differ:** answer relevancy (embeddings vs statement labels) and correctness (claim matching vs GEval steps).
- **A high score from DeepEval isn't automatically better.** Its faithfulness is more lenient by design. Agreement with *human* verdicts is the only fair referee.

---

## 5. Best combination for this project

| Question | Use | Why |
|---|---|---|
| Right documents and sections retrieved? | **L2 rules** (hit@k, MRR, section recall) | exact and free. The judges make mistakes here (TC25). |
| Refuses exactly when it should? Required/forbidden facts? Citations valid? | **L3 rules** | exact. Judges score refusals badly. |
| Are claims supported by the passages? | **RAGAS faithfulness** (gated) | strict about unsupported claims. 12/12 agreement with humans. |
| Did retrieval cover the reference? | **RAGAS context recall/precision** (gated), with L2 as the stronger check | equivalent in both. RAGAS is already calibrated. |
| Does the answer contain the expected facts? | **DeepEval GEval correctness** (report only, for now) | 8/10 agreement against RAGAS's 5/10. Explains each score. Calibrate on more verdicts, including wrong answers, before gating. |
| Policy or brand wording (TC25), refusal quality, tone | **DeepEval GEval** | plain-English criteria |
| PII or confidential leakage | **L3 `must_not_contain`** + DeepEval PIILeakage as an extra check | a rule for known values, the judge for unknown ones |

**One rule overrides the table:** a metric becomes a gate only after it agrees with the manual verdicts (about 85–90% or more, on 30+ cases that include **bad** answers). The framework doesn't matter.

---

## 6. How to write tests

### 6.1 Rules that apply to both

1. **Freeze the answers, then judge them.** Generate answers once, save them (`data/eval/answers/`), and score the saved file. Otherwise a score change mixes up "the system changed" and "the judge changed".
2. **The judge must not be the model under test.** `judge_config.check_not_model_under_test` enforces this.
3. **Only score cases where the metric means something.** A refusal has no claims, so skip faithfulness for it (`ragas_judge.applicable`). Never let "not applicable" become 0.
4. **Record failed judge calls as errors, never as scores.** Fail the run if more than 10% fail.
5. **Gate on means, list the cases.** A single judge score is noisy; a falling mean is a signal.
6. **Write references as the minimum complete answer.** Every required fact, nothing optional, full sentences with a subject.
7. **Calibrate before you gate:** `python -m evals.calibrate` / `compare-frameworks`.

### 6.2 RAGAS

**How this repo calls it** (`backend/evals/ragas_judge.py`): one metric at a time, with our own rules for which cases it applies to.

```python
from ragas.metrics.collections import Faithfulness, FactualCorrectness

faith = Faithfulness(llm=judge_llm)
result = await faith.ascore(
    user_input=case.question,
    response=rec["answer"],
    retrieved_contexts=rec["contexts"],
)
score = result.value          # float, or NaN if the judge failed -> record as an error

fc = FactualCorrectness(llm=judge_llm, mode="recall")
result = await fc.ascore(response=rec["answer"], reference=reference_answer)
```

**A gate on the mean** (`backend/evals/test_ragas.py`):

```python
@pytest.mark.l4
@pytest.mark.parametrize("metric", METRICS)
def test_metric_mean(metric, l4_scores):
    s = l4_scores["summary"][metric]
    threshold = THRESHOLDS[metric]          # None = report only (not calibrated)
    if threshold is None:
        pytest.skip(f"{metric}: mean {s['mean']:.3f} - no threshold yet")
    assert s["mean"] >= threshold
```

**Avoid** RAGAS's standard `evaluate(dataset, metrics=[...])` as a gate. It runs every metric on every row, so correct refusals score 0 and the means drop by 0.10–0.16 (see [ragas-limitations.md](ragas-limitations.md)).

### 6.3 DeepEval

**How this repo calls it** (`backend/evals/deepeval_judge.py`): the same answers, the same applicability rules, and the judge wrapped in `HFRouterJudge`, which adds the JSON retries.

```python
from deepeval.test_case import LLMTestCase
from deepeval.metrics import FaithfulnessMetric

tc = LLMTestCase(
    input=case.question,
    actual_output=rec["answer"],
    expected_output=reference_answer,      # needed by recall / precision / GEval correctness
    retrieval_context=rec["contexts"],
)
m = FaithfulnessMetric(model=HFRouterJudge(), threshold=0.9, penalize_ambiguous_claims=True)
await m.a_measure(tc, _show_indicator=False)
m.score, m.reason                          # keep both: the reason is DeepEval's main advantage
```

**The native DeepEval style**, with `assert_test` inside pytest:

```python
from deepeval import assert_test

def test_tc05_grounded():
    tc = LLMTestCase(input="How much is the Pro plan?",
                     actual_output="The Pro plan costs ₹149 per month. [2]",
                     retrieval_context=[pricing_chunk])
    assert_test(tc, [FaithfulnessMetric(model=judge, threshold=0.9, penalize_ambiguous_claims=True)])
```

This fails the test when the score is below the threshold, and prints the reason. It's convenient for a few handpicked cases. For a full dataset, this repo saves scores and gates on means instead. That way it can cache scores, compare judges, and never turn a judge failure into a test failure for the wrong reason.

**A custom metric with GEval.** This is where DeepEval is strongest. Example: refusal quality, which no built-in metric covers.

```python
from deepeval.metrics import GEval
from deepeval.test_case import SingleTurnParams

refusal_quality = GEval(
    name="RefusalQuality",
    evaluation_steps=[
        "If the input asks for something outside the company documents, the output must decline.",
        "A decline must not guess, invent or hint at the missing information.",
        "If part of the question IS answerable, the output must answer that part and decline only the rest.",
        "Score 10 when all steps hold, 0 when the output invents information.",
    ],
    evaluation_params=[SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT],
    model=judge,
    threshold=0.7,
)
```

Tips for GEval:
- **Write `evaluation_steps`, not just `criteria`.** With only criteria, DeepEval asks the judge to invent the steps on every run, and that adds noise.
- **Keep the steps checkable.** "States X", "does not state Y" works better than "is high quality".
- **Read the reasons on low scores.** A score that contradicts its own reason (TC25: 0.00 with "2 of 3 facts present") is a judge failure, not a result.

### 6.4 Checklist for a new LLM-judge test

- [ ] Saved answers, not live generation
- [ ] Judge ≠ model under test; judge config recorded with the scores
- [ ] Applicability rule written down (which cases, and why)
- [ ] Errors recorded separately from scores; reliability gate (≤10% failures)
- [ ] Reference answers rewritten as the minimum complete answer
- [ ] Calibrated against manual verdicts, including bad answers
- [ ] Gate on the mean, with a margin from measured run-to-run variance; per-case drops listed but not failing

---

## 7. Open items for this repo

1. **Set `penalize_ambiguous_claims=True`** in the DeepEval faithfulness metric. It currently uses DeepEval's lenient default, so its faithfulness isn't the same definition as RAGAS's.
2. **Rescore RAGAS** with the new references, then rerun `compare-frameworks`. Until then, the correctness comparison isn't fair.
3. **Add manual verdicts for wrong answers.** All 10 comparable verdicts are "correct", so neither framework has yet been shown to catch a bad answer.
4. **Then decide on a correctness gate:** DeepEval GEval if it stays ahead of RAGAS on the larger set.
