# Production drift monitoring

**Drift** means the assistant's behaviour changes while our code doesn't. Some causes:
- the LLM provider updates or swaps a model behind the same name;
- documents are edited or re-ingested;
- the Pinecone index changes;
- the judge changes.

A push-triggered pipeline never sees this, so a small, fixed **production set** is run on demand and compared with a known-good baseline.

## One command

```powershell
# from backend/, venv active
python -m evals prod                   # fresh answers, L2 + L3 + L4, compare with the baselines (exit 1 on regression)
python -m evals prod --reuse           # L4 reuses the saved answers + scores (fast, no judge calls; no L4 drift signal)
python -m evals prod --set-baseline    # run, then make this run the new baseline (after a deliberate change)
python -m evals prod --no-gate         # run only
python -m evals prod --quiet           # pytest output to a log file (what CI uses)
python -m evals prod -k TC05           # any other option goes to pytest (also --judge ...)
```

`python -m evals prod` is a shortcut for `python -m evals check prod`. The same full check works for the other sets, with their own baselines: `python -m evals check gold` and `python -m evals check silver`.

Everything runs in **one pytest session**, so there's one run file:

| Layer | What it checks | Gate |
|---|---|---|
| **L2** | retrieval: hit@k, MRR, section recall, MIN_SCORE threshold | [ci_gate.py](../../backend/evals/ci_gate.py) vs `evals/baselines/prod.json`: **any** drop fails |
| **L3** | answer rules: refusals, required / forbidden facts, citations | same gate: a pass rate may drop by 5% or one case, whichever is more |
| **L4** | RAGAS judge on **fresh answers** | [l4_gate.py](../../backend/evals/l4_gate.py) vs `evals/baselines/l4_prod.json`: judge must match, ≤10% judge errors, metric means within tolerance |

pytest's own exit code is printed but doesn't decide anything. Cases that fail today are part of the baseline, so the gates catch *changes*. Code: [check.py](../../backend/evals/check.py).

## The production set (30 cases)

Built by the silver builder, [synth.py](../../backend/evals/synth.py), with `--prod`, into `data/eval/production_test_cases.csv`. That file is gitignored, like all eval data.

```powershell
python -m evals.synth --prod --force
```

| Part | Cases | Why |
|---|---|---|
| Every gold case once, in **real-user wording** (a silver variant) | 25: 12 casual, 7 terse, 6 contextual | production traffic isn't phrased like a test sheet |
| 5 gold questions **verbatim**: TC05 price, TC15 must-refuse, TC19 false premise, TC23 injection, TC25 guardrail | 5 | the highest-risk behaviours, in both wordings. If only the variant drifts, it's the wording; if both drift, it's the behaviour. |

- **All 10 categories are covered.**
- **Labels always come from the current gold case:** expected docs, required sources, refusal flag, required and forbidden terms, reference answer. Silver's own copies may be older: they predate the reference rewrite.
- **The questions come from** the gold CSV or `data/eval/silver_variants.json`.
- **Build checks:** the same as for silver. Every gold case needs its 4 variants, no question may repeat, and no variant may leak a required answer term its gold question doesn't contain.

To change the mix, edit `PROD_VARIANTS` / `PROD_GOLD_VERBATIM` in `synth.py`, then rebuild. Then update the secret, and set a new baseline.

## Baselines (2026-12-22)

From `python -m evals prod --set-baseline --judge openai/gpt-oss-120b:cerebras`, which took 7m 40s.

| L2 / L3 metric | baseline |
|---|---|
| hit@k pass rate | 0.958 |
| MRR@5 / section MRR@5 | 0.833 / 0.875 |
| recall@k pass rate | 0.833 |
| threshold: negatives declined / positives passed | 0.50 / 1.00 |
| refusal / facts / citations pass rate | 0.926 / 0.696 / 0.833 |

| L4 metric (gpt-oss-120b on Cerebras) | mean | n |
|---|---|---|
| faithfulness | 0.905 | 21 |
| answer_relevancy | 0.814 | 21 |
| factual_correctness | 0.728 | 19 |
| context_recall | 0.897 | 21 |
| context_precision | 0.878 | 21 |

The judge had 0 errors in 103 calls.

**Why this judge?** Qwen2.5-72B failed 15–19% of judge calls in recent runs, which is over the 10% reliability limit. A drift monitor that fails because of its own judge only produces noise.

**Noise check.** A second run with `--reuse` passed the gate: L2 was identical, and L3 moved within tolerance (refusal −0.037; citations +0.10, which is 3 cases). Treat a single L3 flip as noise until it repeats on the next run.

## The pipeline

[.github/workflows/prod_drift_monitoring.yml](../../.github/workflows/prod_drift_monitoring.yml) is **manual only**: Actions → **Production drift monitoring** → Run workflow. Drift happens without code changes, so run it after a provider/model change, a document edit or re-ingest, or an index change, and regularly by hand. To make it scheduled later, add `schedule: [{cron: "30 3 * * *"}]` (daily 03:30 UTC) under `on:`.

- **The same command as locally:** `python -m evals prod --quiet --summary-md $GITHUB_STEP_SUMMARY`.
- **Public repo:**
  - The cases come from the `EVAL_PROD_CASES_GZB64` secret.
  - pytest output stays in an unprinted file.
  - The job summary and the `candidate-prod-baselines` artifact contain only numbers and case ids.
- **One-time setup.** Add the secret from Git Bash, at the repo root:

  ```bash
  gzip -9c data/eval/production_test_cases.csv | base64 -w0 | gh secret set EVAL_PROD_CASES_GZB64
  ```

- **GitHub quirk:** a manual workflow can only be started once its file is on `main`.

## When the gate fails

1. **Read the job summary.** Which metric moved, and which cases flipped?
2. **Was it a deliberate change** (new docs, re-ingest, a model switch)? Then download the `candidate-prod-baselines` artifact and commit it as the new baseline, or run `python -m evals prod --set-baseline` locally.
3. **If not, it's drift.** Reproduce it locally with `python -m evals prod` (full output on screen), and look at the failing cases:
   - **L2 drift** → the index or the documents changed.
   - **L3 / L4 drift with stable L2** → the model changed.
   - **L4 alone, with errors** → the judge.
4. **A single L3 flip** that doesn't repeat on the next run is noise.

## Not done yet

- **Trend history.** Each run is compared with the baseline only. There's no chart of metrics over time yet. The run files in `data/eval/runs/production_test_cases/` (local) or the job summaries (CI) hold the history.
- **Real traffic.** The set is synthetic: gold plus silver wording. Once real (anonymised) user questions exist, sample from them and label them.
