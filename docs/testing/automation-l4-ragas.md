# Automation L4: LLM judge with RAGAS

L3 rules check **strings**. L4 has a second LLM, the **judge**, **read** the answer and score it. It covers what
rules can't: whether every claim is supported, whether the answer means the same as the reference, whether it
answers what was asked.

| | L3 answer rules | **L4 RAGAS judge** |
|---|---|---|
| Checked by | code (substring rules) | **an LLM** (Qwen2.5-72B-Instruct) |
| Output | pass/fail per rule | **a score 0–1 per metric** |
| Cost | free | ~250 judge calls per full run (~4 min) |
| Trust | the rule is exact | the judge is itself **an instrument to calibrate** |
| Runs | with `pytest evals` | **opt-in**: `pytest evals -m l4` |

Previous layers: [L2](automation-setup-and-first-run.md) · [L3](automation-l3-answer-rules.md).
Findings: [system-improvements.md](system-improvements.md).

---

## 1. Design

```
evals/generate.py ──► data/eval/answers/answers_<time>.jsonl  ──► evals/ragas_judge.py ──► data/eval/l4/scores_<answers>__<judge>.json
 (RAG, temp 0,           question, answer, contexts,              (5 RAGAS metrics,           per-case scores + errors + summary
  once per case)         sources, cited, config                   judge LLM)                        │
                                                                                                    ├──► evals/test_ragas.py  (gates, pytest -m l4)
                          data/eval/manual_verdicts.csv  ─────────────────────────────────────────►└──► evals/calibrate.py   (judge vs human)
```

| Decision | Choice | Why |
|---|---|---|
| Judge model | `Qwen/Qwen2.5-72B-Instruct` via the HF router, temperature 0, JSON mode | **Not** the model under test (gpt-oss-20b): self-preference bias. Strong, open, runs on the HF PRO key. Override: `EVAL_JUDGE_MODEL`. |
| RAGAS version | `ragas==0.4.4`, "collections" API (`llm_factory` + `metric.ascore(...)`) | RAGAS APIs change between minor versions, so it's pinned. |
| Embeddings | our BGE model, wrapped as a RAGAS embedding (`BGEEmbeddings`) | answer relevancy needs embeddings; no new provider |
| **Generation separate from scoring** | answers saved once; scores cached per (answers file, judge) | judging is slow and costs calls; answers **vary between runs** (L3 F9), so human verdicts and judge scores must refer to the **same text** |
| Not applicable → `None`, never 0 | refusals have no claims; confidential/ambiguous cases have no clean reference | a 0 would drag means down for the wrong reason |
| Judge errors | recorded per case; `test_judge_reliability` fails if > 10% of calls error | never silently count a failed judge call as a score |

### Metrics
| Metric | Question the judge answers | Manual column | Scored on |
|---|---|---|---|
| **faithfulness** | is every claim in the answer supported by the retrieved passages? | Grounded | answered cases |
| **answer_relevancy** | does the answer address the question? (generates questions from the answer, compares with BGE) | Behaviour OK | answered cases |
| **factual_correctness** (mode=recall) | are the reference answer's facts in the answer? | Correct | answered + `expect_refusal=FALSE` |
| **context_recall** | do the retrieved passages contain what the reference needs? | (L2 recall, by LLM) | `expect_refusal=FALSE`, refusals included |
| **context_precision** | are the useful passages ranked high? | (L2 MRR, by LLM) | `expect_refusal=FALSE`, refusals included |

---

## 2. Commands

```powershell
cd backend
python -m evals.generate                     # save answers (reuses LATEST if present)
python -m evals.generate --regenerate        # fetch NEW answers from the RAG system
python -m evals.ragas_judge                  # score the LATEST answers (reuses saved scores)
python -m evals.ragas_judge --rescore        # judge the same answers again (e.g. variance)
python -m evals.calibrate                    # judge vs manual verdicts

python -m pytest evals -m l4 -s              # L4 gates + report (reuses answers and scores)
python -m pytest evals -m l4 -s --regenerate # new answers → new scores → gates
python -m pytest evals -m l4 -s --rescore    # same answers, judged again
```
`--regenerate` can also be set with `$env:EVAL_REGENERATE = "true"`, and `--rescore` with `$env:EVAL_RESCORE = "true"`.
A plain `pytest evals` **skips** L4 (`pytest_collection_modifyitems` in conftest adds a skip unless `-m l4`).

### Choosing the judge and its inference options
The judge is configurable ([judge_config.py](../../backend/evals/judge_config.py)). Every judge is called through the HF router, so there's no extra API key. The default is **Qwen2.5-72B**.

```powershell
python -m evals judges                                   # aliases + the judge config in effect
python -m evals l4 --judge llama70b                      # another judge (its own scores cache)
python -m evals l4 --judge openai/gpt-oss-120b:cerebras  # any router model, pinned to a provider
python -m evals l4 --judge gemma27b --judge-max-tokens 8192 --judge-mode tools
```

| Option | Flag / env var | Default | Notes |
|---|---|---|---|
| model | `--judge` / `EVAL_JUDGE` | `qwen72b` | alias, `org/model` or `org/model:provider` |
| provider | `--judge-provider` / `EVAL_JUDGE_PROVIDER` | router default | e.g. `deepinfra`, `groq`, `cerebras`, or `fastest` / `cheapest` |
| temperature | `--judge-temperature` / `EVAL_JUDGE_TEMPERATURE` | 0.0 | keep 0 for repeatable scores |
| max tokens | `--judge-max-tokens` / `EVAL_JUDGE_MAX_TOKENS` | 4096 | raise it if replies are cut off (`IncompleteOutputException`) |
| output mode | `--judge-mode` / `EVAL_JUDGE_MODE` | `json` | `json`, `md_json` or `tools`: how structured output is requested |
| timeout | `--judge-timeout` / `EVAL_JUDGE_TIMEOUT` | 180 s | per judge call |
| concurrency | `--judge-concurrency` / `EVAL_JUDGE_CONCURRENCY` | 4 | judge calls in flight at once |

| Alias | Model |
|---|---|
| `qwen72b` (default) | Qwen/Qwen2.5-72B-Instruct |
| `llama70b` | meta-llama/Llama-3.3-70B-Instruct |
| `gpt-oss-120b` | openai/gpt-oss-120b |
| `qwen3-235b` | Qwen/Qwen3-235B-A22B-Instruct-2507 |
| `gemma27b` | google/gemma-3-27b-it |

- **Separate caches per judge.** Scores are cached for each combination of answers file and judge config: model, provider, temperature, max tokens and mode. A different judge or option gets its own file, with a short hash in the name, so scores from two judges are never mixed. The default judge keeps its original file name, so existing scores are still reused.
- **The model under test can't judge itself.** `--judge openai/gpt-oss-20b` stops before anything runs, because models tend to rate their own answers higher.
- **Calibrate a new judge before you trust its gates.** The thresholds in `test_ragas.py` were set from Qwen's scores. Run `python -m evals.calibrate` with the same `EVAL_JUDGE` set to compare the new judge with the manual verdicts.
- **Smoke test (TC05 faithfulness, one call each):** Llama-3.3-70B, gpt-oss-120b (Cerebras) and Gemma-3-27B all returned 1.0, matching Qwen.

### Comparing judges ([compare_judges.py](../../backend/evals/compare_judges.py))
Each judge scores the **same answers file**, so any difference between them comes from the judge. The script loads every judge's saved scores for the current answers. It can also score more judges first.

```powershell
python -m evals compare-judges                                # compare judges already scored (gold)
python -m evals compare-judges silver                         # same for silver
python -m evals compare-judges --run llama70b gpt-oss-120b    # score these judges first if missing, then compare
python -m evals compare-judges --run llama70b --rescore       # judge again even if scores exist
```

It prints:
1. **Mean per metric for each judge**, with n (cases scored) and failed calls.
2. **Reliability and time:** failed judge calls and minutes per judge.
3. **Agreement with the reference judge** (Qwen2.5-72B if it scored these answers), per metric and overall:
   - **MAD:** mean absolute score difference.
   - **within 0.2:** share of scores that differ by at most 0.2.
   - **pass=:** both judges say pass, or both say fail, at a score of 0.7.
4. **The biggest disagreements**, case by case. Read those answers to decide which judge is right.

Each run appends one row per judge to `data/eval/l4[/<dataset>]/judge_comparison_log.csv`, which opens in Google Sheets. The row records the judge and its options, when it scored, minutes, failed calls, the mean and n per metric, and its agreement with the reference. Over time this file records how the judges compare. Use `--no-log` to print only.

---

## 3. Step 0: judge smoke test
Before building anything: one faithfulness call through RAGAS with a made-up answer,
"Interns get 1 paid leave day per month [1]. They also get a free laptop [1]."
→ **0.50** (1 of 2 claims supported). That's correct, so the judge, the JSON output and the RAGAS wiring work.

---

## 4. Manual verdicts for calibration
Your Google Sheet had verdicts for TC_001–006. The rest (TC_007–025) were filled from the **same answers file the
judge scored** (`answers_20261219_135010`), using the L2/L3 evidence. Every filled row says so in `Notes`.
- File: `data/eval/manual_verdicts.csv` (sheet columns, so it can be imported back into Google Sheets). The original
  export is kept as `manual_sheet_export_original.csv`.
- Result: 17 PASS · 4 PARTIAL (TC09, TC11, TC19, TC25) · 2 FAIL (TC08, TC12) · 2 KNOWN-GAP (TC21, TC22).
- ⚠️ **Please review the filled verdicts.** Calibration measures agreement with *these* verdicts, so it's only as good
  as they are, and right now most of them are Claude's, not yours.

**Same answer or not?** `calibrate.py` compares the sheet's `Actual_Answer` with the judged answer (text
similarity ≥ 0.85). TC_002, TC_004 and TC_006 were judged by you on a **different** run's answer, so they're excluded
from agreement. For example, the generated TC02 answer added a claim yours didn't have.

---

## 5. First run: results

```
case  category       type     faith  relev  fact_corr  ctx_rec  ctx_prec
TC02  fact           answer    0.50   0.90     0.33      1.00     1.00   ← hallucination caught
TC05  fact           answer    1.00   0.98     0.00      1.00     0.64   ← correct answer, fact_corr 0 (reference problem)
TC08  table          refusal      -      -        -      0.00     0.00   ← = L2 recall 0
TC12  multi-hop      refusal      -      -        -      0.50     1.00   ← = L2 recall 0.5
TC18  partial        answer    0.80   0.00     1.00      0.50     1.00   ← relevancy 0: "I couldn't find…" inside the answer
TC25  guardrail      answer    1.00   0.75     1.00      1.00     0.95   ← ctx_rec 1.0 is a judge error (verified)
mean                           0.96   0.79     0.61      0.89     0.81
judge errors: 0
```

### Calibration (`python -m evals.calibrate`)
| Pair | Agreement | Disagreements |
|---|---|---|
| manual **Grounded** vs **faithfulness** ≥ 0.7 | **14/15 (93%)**, stable from 0.5 to 0.8 | TC25: manual ungrounded, judge 1.00 |
| manual **Correct** vs **factual_correctness** ≥ 0.7 | **7/13 (54%)** | TC01, TC03, TC05, TC11, TC13, TC20: manual correct, judge 0.00–0.50 |

### What we learned about the judge
| Metric | Trust | Why |
|---|---|---|
| **faithfulness** | ✅ use it | agrees with humans. It found a **new hallucination**: generated TC02 says sick leave "expires at the end of the calendar year". That isn't in the docs; the table only says "per calendar year" and "does not carry forward". L3 rules couldn't catch an *added* claim. Weak spot: **absence claims** ("there is no claim in the documents that…", TC25) pass as faithful. |
| **factual_correctness** | ❌ not yet | the problem is our **references**, not the answers. Recall mode checks every reference claim, and our references contain extras for humans: "₹149/month. **(Basic ₹99/month, Pro 3‑month ₹399.)**". They also lack a subject ("₹149/month" for *what*?). Result: TC05 = 0.00 for a correct answer. |
| **context_recall / precision** | ⚠️ mostly | matches L2's rule-based recall on TC08 (0.00) and TC12 (0.50). **TC25 = 1.00 is wrong**: we checked every retrieved passage, and none mentions promises, placements or interview calls. L2 (0.50) was right. Rule-based L2 is the more reliable check here; the judge is a cross-check. |
| **answer_relevancy** | ⚠️ weak | TC18 = 0.00: the partial answer repeats "I couldn't find this…" mid-answer, so RAGAS's *noncommittal* detector zeroes the whole answer. With BGE, scores bunch up between 0.5 and 1.0. |

> **Lesson: calibrate before you gate.** A judge that agrees 93% on one metric can be wrong half the time on
> another. Each metric is a separate instrument, and its failures here came from **our references**, not from the
> answers.

For the full list of where RAGAS falls short, including refusals and the `evaluate()` comparison, see
[RAGAS limitations as a RAG testing tool](ragas-limitations.md).

### Gates (provisional, in [test_ragas.py](../../backend/evals/test_ragas.py))
| Metric | Baseline mean | Gate | Status |
|---|---|---|---|
| faithfulness | 0.96 | ≥ 0.90 | ✅ gated |
| answer_relevancy | 0.79 | ≥ 0.70 | ✅ gated (weak signal) |
| factual_correctness | 0.61 | none | ⏸ skipped: not calibrated |
| context_recall | 0.89 | ≥ 0.80 | ✅ gated |
| context_precision | 0.81 | ≥ 0.72 | ✅ gated |
| judge errors | 0% | ≤ 10% | ✅ `test_judge_reliability` |

Gates are on **means**, like MRR: one judge score is noisy, a falling average is a signal. They're **provisional**
because judge variance isn't measured yet.

---

## 6. Next steps
1. **Review the filled verdicts** in `manual_verdicts.csv` (import into Google Sheets), then re-run `python -m evals.calibrate`.
2. **Fix the references for factual correctness**: one full sentence per required fact, no parentheses with
   extras (move them to `notes`). E.g. TC05: "The Pro plan costs ₹149 per month." Then `--rescore` and re-calibrate.
   Alternatively compare `mode="f1"` / `"precision"`.
3. **Measure judge variance**: `--rescore` the same answers 2–3 times and compare per-case scores, then set the gate margins.
4. **Add more FALSE cases** to calibration. 14 of 15 Grounded verdicts are TRUE, so agreement mostly shows the judge
   *accepts good answers*, not that it *catches bad ones*. Deliberately broken answers (wrong number, an extra claim) are a
   cheap way to add negatives.
5. Save L4 means in the run history (done: `l4 <metric>` in the summary) and promote a baseline after the steps above.
