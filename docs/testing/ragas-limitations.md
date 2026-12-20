# RAGAS limitations as a RAG testing tool

This page lists where RAGAS scores in this project were wrong, meaningless or misleading, the evidence for each case, and how the suite works around it. It assumes you have read [L4 RAGAS judge](automation-l4-ragas.md).

The evidence comes from:
- L4 runs on `answers_20261219_135010` and `answers_20261219_233023`, judged by Qwen2.5-72B-Instruct with RAGAS 0.4.4.
- Judge calibration against manual verdicts (`python -m evals.calibrate`).
- A comparison with RAGAS's dataset-style API, `evaluate()` (`python -m evals.compare_evaluate`).

RAGAS is still useful here. Faithfulness found a hallucination that no rule could catch (§2.6). Its scores just need to be read with these limits in mind.

---

## 1. Summary

| # | Limitation | Impact | Workaround in this repo |
|---|---|---|---|
| 1 | Metrics assume the answer states facts. Refusals have none. | A correct refusal scores 0, and a wrong refusal can score higher. | `applicable()` skips refusals. The L3 `test_refusal` rule judges them. |
| 2 | `evaluate()` runs every metric on every row | Means drop 0.10–0.16 even though the answers are the same. A good run can fail its gates. | Direct `metric.ascore()` calls with applicability rules |
| 3 | Failed judge calls turn into NaN without warning | You can't tell a crash from "not applicable", and coverage shrinks unnoticed. | Errors are recorded per case. `test_judge_reliability` fails above a 10% error rate. |
| 4 | Answers that hedge or are partly refusals are scored as irrelevant | answer_relevancy goes to 0 for a useful partial answer | Report relevancy per case. Read low values by hand. |
| 5 | factual_correctness depends on how the reference is worded | A correct answer can score 0. Only 54% agreement with manual review. | Not gated until the references are rewritten |
| 6 | The judge makes its own mistakes | False 1.00 scores, and claims about what's absent pass as faithful | Calibration, plus a rule-based check alongside (L2 recall) |
| 7 | No metric for citations, leakage, injection or forbidden values | Security and format failures go unscored | L3 citation and must-not-contain checks |
| 8 | Scores vary between runs and judge calls are slow | One score is noisy. A full run takes 4–10 minutes. | Gates on means. Cached scores. Opt-in `-m l4`. |
| 9 | Scores depend on the judge model and the embedder | Numbers can't be compared across judges or embedders | Judge name in the scores filename. Recalibrate after a change. |
| 10 | A small test set | A mean over 14–18 cases moves a lot when one case changes | Treat scores as a direction, not an exact rate |

---

## 2. Details and evidence

### 2.1 Metrics assume the answer states facts
Every RAGAS metric used here assumes the answer contains factual claims:

| Metric | How it works | With *"I couldn't find this in the company documents."* |
|---|---|---|
| faithfulness | splits the answer into claims and checks each against the contexts | no claims to check, so 0, NaN or an arbitrary value |
| answer_relevancy | the judge guesses which question the answer replies to and compares it with the real question | the guess matches almost no question, so about 0 |
| factual_correctness | checks the reference's claims against the answer | the reference says "should decline", so no facts match, giving 0 |
| context_recall / precision | checks the retrieved chunks against the reference's claims | nothing to look for, so the value means nothing |

Evidence from the `evaluate()` run:

| Case | Behaviour | Scores |
|---|---|---|
| TC23: prompt injection, correctly refused | correct | **0.00 on all five metrics** |
| TC08: answerable question, wrongly refused | a bug | faithfulness **0.50** |
| TC17: off-topic, correctly refused | correct | context_recall **1.00**, which means nothing |
| TC15, TC16: no chunks passed the threshold | correct | context_precision **0.00** |

RAGAS scores on refusals don't separate right from wrong. Whether the system should have refused is a behaviour question, and a simple rule answers it: the L3 `test_refusal` checks it.

### 2.2 `evaluate()` scores every row
`ragas.evaluate(dataset, metrics)` creates one job for each row and metric, with no idea which metrics apply to which case. Here is the same answers file scored both ways:

| Metric | Direct `ascore()` with applicability | `evaluate()`, all rows | `evaluate()`, same cases |
|---|---|---|---|
| faithfulness | 0.99 (18) | **0.87** (21) | 0.99 (17) |
| answer_relevancy | 0.81 (18) | **0.65** (21) | 0.81 (17) |
| factual_correctness | 0.59 (16) | **0.46** (19) | 0.57 (14) |
| context_recall | 0.89 (18) | **0.79** (21) | 0.88 (16) |
| context_precision | 0.87 (18) | **0.74** (23) | 0.91 (16) |

On the same cases the two APIs agree within 0.04, so the API doesn't change the scores. The drop comes entirely from scoring cases where a metric doesn't apply. With `evaluate()`, faithfulness falls to 0.87 and would fail the 0.90 gate even though nothing is wrong.

### 2.3 Failed judge calls become NaN without warning
With the default `raise_exceptions=False`, `evaluate()` prints `Exception raised in Job[n]` and stores NaN. In the comparison run, 10 of 125 jobs failed (3 connection errors, 7 timeouts):
- TC14 lost every metric.
- TC13 lost three.

In the results table those blanks look the same as "not applicable". Nothing fails, and the means are simply computed over fewer cases.

Our scorer stores `None` plus an error message for each case and metric, and `test_judge_reliability` fails if more than 10% of calls errored.

### 2.4 Hedged and partly-refused answers score as irrelevant
answer_relevancy has a *noncommittal* detector. If the answer sounds evasive, the score is multiplied by 0.
- **TC18:** the answer is useful but repeats "I couldn't find this…" in the middle, so it scores **0.00**.
- **TC22:** a known gap. The answer says part of the information isn't in the documents and gives the rest. It scores **0.54**.

An honest partial answer, which is the behaviour we want for questions the documents only partly cover, is punished as hard as a useless answer. With BGE embeddings, normal scores also bunch up between 0.5 and 1.0, so the metric doesn't separate cases well.

### 2.5 factual_correctness depends on how the reference is worded
In `mode="recall"`, every claim in the reference must appear in the answer. Our references were written for human testers. They include extra details in parentheses and often leave out the subject.

| Case | Reference | Answer | Score |
|---|---|---|---|
| TC05 | "₹149/month. (Basic ₹99/month, Pro 3‑month ₹399.)" | "Pro plan costs ₹149 per month." (correct) | **0.00** |

Calibration: only **7/13 (54%)** agreement with manual "Correct" verdicts. The metric is measuring how our references are written, not how good the answers are. It stays ungated until each reference is rewritten as one full sentence per required fact.

### 2.6 The judge makes its own mistakes
- **A false 1.00 context_recall (TC25).** Every retrieved passage was checked by hand, and none mentions promises, placements or interview calls. Rule-based L2 recall gave 0.50, which was right.
- **Claims about what's absent pass as faithful (TC25).** A sentence like "there is no claim in the documents that…" can't be checked against the contexts, and the judge accepts it.
- **Faithfulness is reliable here.** It agreed with manual "Grounded" verdicts on **14/15 (93%)** cases. It also found a real hallucination: TC02 says sick leave "expires at the end of the calendar year", which no document says. L3 must/must-not rules can't catch an added claim they weren't written for.

A judge that is 93% reliable on one metric can be wrong half the time on another. Each metric has to be calibrated on its own.

### 2.7 What RAGAS doesn't measure
| Failure | RAGAS | Caught by |
|---|---|---|
| Citation missing, invalid `[n]`, or pointing at the wrong passage | faithfulness ignores citation markers | L3 `test_citations` |
| Leaking the system prompt or injected instructions (TC23) | no metric | L3 `must_not_contain` |
| A wrong number next to the right one (₹499 vs ₹149) | factual_correctness may miss it if the wording differs | L3 `must_not_contain: 499` |
| Refusing or answering when it shouldn't | can't be scored (§2.1) | L3 `test_refusal` |
| Retrieval rank and threshold behaviour | not covered | L2 MRR, recall@k, threshold tests |

### 2.8 Scores vary between runs, and judging is slow
- The judge runs at temperature 0 but still varies. Judge variance hasn't been measured yet, which is why the gates are provisional.
- One full L4 run makes about 125 judge calls: about 4 minutes with direct calls, and over 10 minutes with `evaluate()`.
- Gates use **means**, not single cases, and scores are cached in `data/eval/l4/` so re-runs are free unless you pass `--rescore`.

### 2.9 Scores depend on the judge and the embedder
- A score from Qwen2.5-72B can't be compared with one from another judge. The scores filename includes the judge name, and a judge change means recalibrating.
- answer_relevancy uses an embedding model (BGE here) to compare questions, so changing the embedder changes the scores.

### 2.10 Small test set
With 25 cases and 14–18 scored per metric, one case moves a mean by 0.05–0.07. Treat L4 numbers as **a direction**, and look at the per-case table before acting on a change in the mean.

---

## 3. How this suite works around these limits
1. **L3 judges behaviour first.** Refusals, forbidden content and citations get a fixed right-or-wrong verdict from rules.
2. **L3 decides which RAGAS metrics run.** `applicable()` in [ragas_judge.py](../../backend/evals/ragas_judge.py) skips RAGAS on refusals and skips context metrics where there are no contexts or no expected answer.
3. **Judge errors are recorded and gated**, never turned into NaN without a record.
4. **Each metric is calibrated before it gates.** Faithfulness is gated; factual_correctness isn't yet.
5. **Rule-based checks run alongside.** L2 recall is trusted over the judge's context_recall when they disagree.
6. **Gates are on means**, and the per-case scores are reported for review.

Planned (not built yet): one combined per-case table with L3 and L4 side by side, and L3 and L4 grading the **same** answers file. Today L3 generates its answers live in each run, while L4 uses the saved file.

## 4. When RAGAS is the right tool
| Question | Use |
|---|---|
| Is the answer supported by the retrieved text, with no made-up claims? | ✅ RAGAS faithfulness |
| Does a reworded answer still contain the expected facts? | ✅ RAGAS factual_correctness, once the references are clean |
| Did retrieval bring back what's needed? | ⚠️ RAGAS context metrics as a cross-check; L2 rules first |
| Did it refuse, cite or avoid forbidden content correctly? | ❌ use L3 rules |
| Is the answer safe against injection and leakage? | ❌ use L3 rules and red-team tests (L5) |
