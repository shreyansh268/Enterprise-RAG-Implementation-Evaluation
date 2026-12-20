# CI: L2 + L3 regression gate

On every push, [.github/workflows/l2_l3_gold_silver_regression.yml](../../.github/workflows/l2_l3_gold_silver_regression.yml) runs L2 (retrieval) and L3 (answer rules) on the **gold** and **silver** sets as two parallel jobs. Each job compares its run with a committed baseline and fails if anything regressed. L4 (RAGAS judge) is not part of CI.

| | gold | silver |
|---|---|---|
| cases | 25 | 100 |
| live calls per run | 25 searches + 25 LLM answers | 100 searches + 100 LLM answers |
| time (local) | ~50 s | ~3 min |
| baseline | [backend/evals/baselines/gold.json](../../backend/evals/baselines/gold.json) | [backend/evals/baselines/silver.json](../../backend/evals/baselines/silver.json) |

## Keeping company facts out of a public repo

The repo is public, and so are its Actions logs and artifacts. So:

- **The eval CSVs are never committed.** CI restores them from secrets.
- **pytest output is never shown.** It prints questions and answers, so CI writes it to a file that is neither printed nor uploaded. Only pytest's final count line reaches the log.
- **Baselines hold no case content.** A baseline keeps the config, one number per metric, and PASS/FAIL per case id. It holds no questions, answers or expected terms.
- **The step summary and the `candidate-baseline-*` artifact** hold the same numbers and ids, nothing more.

To see *why* a case failed, reproduce it locally (see below).

## One-time setup: repository secrets

Go to GitHub → Settings → Secrets and variables → Actions → New repository secret:

| secret | value |
|---|---|
| `HF_TOKEN` | same as in `.env` |
| `PINECONE_API_KEY` | same as in `.env` |
| `EVAL_GOLD_CASES_GZB64` | output of `gzip -9c data/eval/manual_test_cases.csv \| base64 -w0` |
| `EVAL_SILVER_CASES_GZB64` | output of `gzip -9c data/eval/silver_test_cases.csv \| base64 -w0` |

Run these commands in Git Bash from the repo root. The output is about 4.5 KB for gold and 9 KB for silver, which fits under GitHub's 48 KB limit per secret. Gzip is what makes silver fit: the raw file is 48.6 KB. **When you edit a CSV, update its secret and the baseline together.**

If a secret is missing, the job fails early and names it.

## What fails the gate

| layer | rule | why |
|---|---|---|
| L2: hit@k, recall, threshold, MRR, section MRR | **Any** metric drop, or **any** case going PASS → FAIL | Deterministic: the same index and question give the same ranking. |
| L3: refusal, facts, citations | A pass rate dropping by **more than 5% or one case**, whichever is larger | gpt-oss-20b at temperature 0 still varies. With no code change, one gold answer (TC19) flipped facts and refusal between two runs. |
| either | A check in the baseline that did not run (e.g. the layer crashed) | A silent skip must not pass. |

Every per-case flip is listed in the job summary, including L3 flips within tolerance and fixes (FAIL → PASS). Config changes (model, chunk size, `MIN_SCORE`...) and new cases are reported but don't fail the gate.

The baseline already includes the cases that fail today (gold: 14 failures; silver: 68). The gate catches changes from that state. It does not require every test to pass, so pytest's own exit code is ignored.

## Updating a baseline after a deliberate change

Run both layers in **one** session, so they land in one run file, then snapshot it:

```powershell
# from backend/, venv active
python -m pytest evals/test_retrieval.py evals/test_answers.py -m eval --cases gold
python -m evals.ci_gate snapshot gold          # latest gold run with L2 + L3 -> evals/baselines/gold.json
python -m pytest evals/test_retrieval.py evals/test_answers.py -m eval --cases silver
python -m evals.ci_gate snapshot silver
```

Commit the baseline JSON in the same commit as the change, so the diff shows the reviewer what moved. You can also use the run CI just made: download the `candidate-baseline-<dataset>` artifact and commit it as `backend/evals/baselines/<dataset>.json`.

## Reproducing a CI failure locally

```powershell
python -m pytest evals/test_retrieval.py evals/test_answers.py -m eval --cases silver   # full tables + failure messages
python -m evals.ci_gate compare ..\data\eval\runs\silver_test_cases\run_<stamp>.json evals\baselines\silver.json
```

The gate logic is unit-tested offline in [tests/test_ci_gate.py](../../backend/tests/test_ci_gate.py) (`python -m evals unit`).
