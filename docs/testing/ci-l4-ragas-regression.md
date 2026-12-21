# CI: L4 RAGAS regression gate (manual trigger)

[.github/workflows/l4_ragas_gold_silver_regression.yml](../../.github/workflows/l4_ragas_gold_silver_regression.yml) generates fresh answers from the current code, scores them with the RAGAS judge, and compares the scores with a committed baseline. It runs only when started by hand, because it is slow and costs judge calls:

GitHub → Actions → **L4 RAGAS regression (manual)** → Run workflow → choose `gold`, `silver` or `both`, and the branch.

| | gold | silver |
|---|---|---|
| cases | 25 | 100 |
| judge | Qwen2.5-72B-Instruct | gpt-oss-120b on Cerebras |
| time (local) | ~6 min | ~20 min |
| baseline | [l4_gold.json](../../backend/evals/baselines/l4_gold.json) | [l4_silver.json](../../backend/evals/baselines/l4_silver.json) |

**Why two judges?** The L4 thresholds in `test_ragas.py` were calibrated on Qwen, so gold keeps Qwen. On silver, Qwen failed about 15% of judge calls and took 1h47m, which is over the 10% reliability limit. gpt-oss-120b on Cerebras scored all of silver with no errors in 20 minutes. Keep in mind it's from the same model family as the model under test (gpt-oss-20b), so it may rate the answers a little higher. That doesn't affect regression detection, which only compares a judge with itself.

**Each baseline records its judge, and CI uses exactly that judge** (`python -m evals.l4_gate judge-env`). To change a judge, commit a baseline scored by the new judge.

## What fails the gate ([backend/evals/l4_gate.py](../../backend/evals/l4_gate.py))

| rule | why |
|---|---|
| Judge config differs from the baseline's | Scores from different judges aren't comparable. |
| More than 10% of judge calls failed | The judge is unreliable, so its means say little. This is the same limit as `test_judge_reliability`. |
| A metric mean drops by more than its tolerance | faithfulness 0.05, answer_relevancy 0.05, context_recall 0.05, context_precision 0.08 |

Reported, but never failing on their own:
- **factual_correctness.** It isn't calibrated: the reference answers contain extra facts, which causes false failures.
- **Changes in n**, the number of cases a metric scored. For example, more refusals leave fewer answers to judge.
- **Single cases whose score dropped by 0.5 or more.**

**Where the tolerances come from:** three gold answer sets, each judged by Qwen on 2026-12-19. Their means moved by up to 0.03 (faithfulness), 0.015 (answer_relevancy), 0.0 (context_recall) and 0.056 (context_precision). Those differences include both answer changes and judge noise, which is what a CI run sees too. Tighten the tolerances once judge variance on identical answers is measured (see [automation-l4-ragas.md](automation-l4-ragas.md)).

pytest's L4 threshold tests (`test_ragas.py`) are not used here. The gate compares with the baseline instead.

## Keeping eval content private (public repo)

This works the same way as the [L2/L3 gate](ci-eval-regression.md):
- The eval CSVs come from the same secrets.
- The output of generation and judging, which prints questions and answers, goes to a file that is never printed or uploaded.
- A baseline keeps the judge config, the mean, n and error count per metric, and the score per case ID. It contains no answers and no judge error messages.

## Updating a baseline

Either way works:

- **From CI (preferred).** Run the workflow on the branch with the change. Download the `candidate-l4-baseline-<dataset>` artifact and commit it as `backend/evals/baselines/l4_<dataset>.json`.
- **Locally**, from `backend/` with the venv active:

  ```powershell
  $env:EVAL_JUDGE = "qwen72b"; python -m evals.ragas_judge --regenerate
  python -m evals.l4_gate snapshot ..\data\eval\l4\scores_answers_<stamp>__Qwen2.5-72B-Instruct.json
  # silver:
  $env:EVAL_CASES = "..\data\eval\silver_test_cases.csv"; $env:EVAL_JUDGE = "gpt-oss-120b"; $env:EVAL_JUDGE_PROVIDER = "cerebras"
  python -m evals.ragas_judge --regenerate
  python -m evals.l4_gate snapshot ..\data\eval\l4\silver_test_cases\scores_answers_<stamp>__gpt-oss-120b-cerebras_<hash>.json
  ```

  Note that `--regenerate` updates your local `LATEST` answers. Set `EVAL_ANSWERS_DIR` to a scratch folder to keep it.

## Reproducing a CI failure locally

Score fresh answers with the baseline's judge, as above, then:

```powershell
python -m evals.l4_gate compare <scores file> evals\baselines\l4_gold.json
```

Read the per-case drops in the "L4 RAGAS report" of `python -m evals l4`, or open the answers file next to the scores file.

The gate logic is unit-tested offline in [tests/test_l4_gate.py](../../backend/tests/test_l4_gate.py).
