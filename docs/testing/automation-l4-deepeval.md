# L4 DeepEval layer: how it differs from RAGAS

A small second L4 layer, [backend/evals/deepeval_judge.py](../../backend/evals/deepeval_judge.py). It scores **the same saved answers** as the RAGAS layer, and holds everything else fixed too:
- the same judge (Qwen2.5-72B, via [judge_config.py](../../backend/evals/judge_config.py));
- the same reference answers;
- the same rules for which cases a metric applies to (`ragas_judge.applicable`).

So any difference in the scores comes from the framework. It's opt-in and isn't part of CI.

```powershell
# from backend/, venv active
pip install -r requirements-deepeval.txt   # once
python -m evals l4-deepeval                # score the saved gold answers (cached; --rescore to judge again)
python -m evals compare-frameworks         # DeepEval vs RAGAS vs the manual verdicts (no judge calls)
```

## Metric by metric

| metric | RAGAS 0.4 | DeepEval 4.3 |
|---|---|---|
| faithfulness | splits the answer into claims, checks each against the passages | same idea: claims vs "truths" extracted from the passages |
| answer_relevancy | judge writes questions the answer could answer, then **embedding** similarity to the real question | judge labels each statement of the answer relevant or not. **No embeddings.** |
| factual_correctness | built-in metric (recall mode): share of reference claims in the answer | **no built-in equivalent.** We use GEval, a metric defined by written evaluation steps. Ours mirror RAGAS's recall mode. |
| context_recall | reference sentences attributable to the passages | ContextualRecallMetric: same idea |
| context_precision | relevant passages ranked high | ContextualPrecisionMetric: same idea, weighted by rank |

## Other differences

| | RAGAS | DeepEval |
|---|---|---|
| explains each score | no | **yes**: a reason per score (saved in the gitignored scores file) |
| custom metrics | write a metric class | GEval: describe the steps in plain English |
| bad judge JSON | `instructor` retries on schema errors | **no retry** on the custom-model path. We added 2 retries in `HFRouterJudge`. |
| bad judge output in general | our layer records every failure as an error | **can become a silent 0.00** (see below) |
| telemetry | none | **on by default**. Switched off here (`DEEPEVAL_TELEMETRY_OPT_OUT=1`, `llm` eval mode). |
| side effects | none | auto-loads a pytest plugin (warnings filtered in `pytest.ini`). It conflicts with `huggingface-hub` over `click`, so it lives in `requirements-deepeval.txt`. |
| speed (gold, 25 answers) | 6.6 min | 9.2 min (more judge calls per metric) |

## First comparison (gold, answers_20261219_233023, Qwen judge)

> ⚠️ The RAGAS scores are from **before** the reference-answer rewrite, and DeepEval used the new references. Only faithfulness and answer_relevancy are a fair comparison until RAGAS is rescored (`python -m evals l4 --rescore`).

**Means per metric**, on the cases both frameworks scored:

| metric | n | RAGAS | DeepEval | MAD |
|---|---|---|---|---|
| faithfulness | 17 | 0.99 | 1.00 | 0.01 |
| answer_relevancy | 18 | 0.81 | 0.91 | 0.20 |
| factual_correctness* | 16 | 0.59 | 0.82 | 0.38 |
| context_recall* | 18 | 0.89 | 0.92 | 0.03 |
| context_precision* | 18 | 0.87 | 0.79 | 0.10 |

\* used the references, so not yet a fair comparison. MAD = mean absolute difference per case.

**Agreement with the manual verdicts**, at a pass mark of 0.7:

| check | RAGAS | DeepEval |
|---|---|---|
| Grounded vs faithfulness | 12/12 | 12/12 |
| Correct vs factual_correctness | 5/10 | 8/10 |

**What this shows so far:**
- **Faithfulness: the two agree.** It's the trusted metric in both.
- **answer_relevancy: DeepEval is higher and less noisy on partial answers.** RAGAS scored TC18 0.00 because the answer repeats the refusal sentence, which its "noncommittal" detector catches. DeepEval scored 0.83 and explained the deduction.
- **Correctness: DeepEval agreed with the manual verdicts more often (8/10 vs 5/10),** but part of the gap is the newer references. Rescore RAGAS before drawing a conclusion.

## Failure modes found while building it

1. **Malformed JSON from Qwen**, at temperature 0, in JSON mode: `{"cclaims": …}`, `{"censored": …}`, a key named `"c"`, or a run of repeated `c1a1a1…`. DeepEval crashes with a `KeyError`. Retries fixed most of these. One error remained after retries (TC04 faithfulness, `KeyError: 'truths'`).
2. **Silent zeros.** In the full run, TC12 context_precision scored **0.00**, with a reason saying there were no passages, although there were 5. TC25 correctness scored **0.00**, although its reason described 2 of 3 facts present. Re-running gave 1.00 and 0.70. Both were bad judge replies that DeepEval turned into scores without reporting an error. The layer now records context_precision as an error when the verdict count doesn't match the passage count. A GEval score that contradicts its own reason can't be caught automatically.

**Lesson:** DeepEval's reasons make a wrong score easy to spot when you read it. That's also why scores shouldn't be trusted unread: always read the reasons on the biggest disagreements (`compare-frameworks` lists them).

## Not done yet

- **Gating:** DeepEval isn't gated. `test_deepeval.py` checks judge reliability only, and reports the means. Calibrate against more manual verdicts first.
- **Coverage:** no silver run and no CI.
