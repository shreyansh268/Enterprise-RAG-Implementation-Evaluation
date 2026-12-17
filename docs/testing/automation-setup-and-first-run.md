# Automation setup and first run (L2: retrieval)

The first automated layer answers one question for each test case:
**did the right document come back from the search?**
No LLM is involved, only embedding + Pinecone search. That makes these tests cheap, fast (~0.5 s per case) and
deterministic: the same index and the same question always give the same ranking.

Where this fits ([test-strategy.md](test-strategy.md), path to automation):

| Layer | Checks | Status |
|---|---|---|
| L1 | Unit tests (chunker, prompt, metrics) | ✅ `pytest` |
| **L2** | **Retrieval: hit@k, MRR, recall** | **🟡 hit@k + MRR done** |
| L3 | Rules: refusal string, must/must-not contain, citations | later |
| L4 | LLM judge (RAGAS) | later |

---

## 1. Concepts

**Document-level relevance.** A retrieved chunk counts as relevant when its `doc_id` is one of the case's
`expected_doc_ids`. Chunk-level labels would be more precise, but they break every time you re-chunk.

**Rank.** The position (1-based) of the first relevant chunk in the results.

**hit@k.** Pass if at least one of the top-k chunks is relevant. Averaged over cases, it gives the
"hit rate".

```
"How much is the Pro plan?"   expected: OLLY-PRD-002 / OLLY-FAQ-008
  rank 1  OLLY-INT-005   ✗  intern FAQ
  rank 2  OLLY-PRD-002   ✓  <- first relevant -> rank = 2
  rank 3  OLLY-FAQ-008   ✓
  hit@1 = FAIL   hit@2 = PASS   hit@5 = PASS
```

Why k = 5? `TOP_K=5` in `.env` is how many chunks the LLM actually sees. If the right doc isn't in the
top 5, the LLM can't possibly answer correctly, however good the prompt is.

---

## 2. Setup, step by step

### Step 1: machine-readable expectations
Code can't parse `OLLY-HR-003 §3.2 Interns / §12 HR FAQ`. So we add a column after `expected_sources`:

| Column | Example | Rule |
|---|---|---|
| `expected_doc_ids` | `OLLY-HR-003;OLLY-FAQ-008` | `;`-separated. **Any** listed doc counts as correct. Leave empty when no source is correct (negative / injection cases). |

Add the same column to your Google Sheet, so the sheet and the CSV stay in sync.

### Step 2: keep live tests separate from unit tests
[backend/pytest.ini](../../backend/pytest.ini):
```ini
[pytest]
testpaths = tests          # plain `pytest` = fast offline unit tests only
markers =
    eval: calls the live RAG system (HF + Pinecone); slow, needs .env keys
```
Unit tests run on every change. Evals run on demand (`pytest evals`) because they need network, API keys
and the ingested index.

### Step 3: the framework files
```
backend/
├─ pytest.ini
├─ evals/                       live evaluation suite (opt-in)
│  ├─ dataset.py                CSV -> Case objects  (EVAL_CASES env var overrides the path)
│  ├─ metrics.py                pure metric functions: first_relevant_rank, hit_at_k, reciprocal_rank
│  ├─ conftest.py               fixtures + end-of-run report table
│  └─ test_retrieval.py         test_hit_at_k (one per case) + test_mrr (one aggregate)
└─ tests/
   └─ test_eval_metrics.py      unit tests for the metrics themselves (offline)
```

| Piece | pytest concept | Why |
|---|---|---|
| `load_cases()` + `@pytest.mark.parametrize("case", ..., ids=lambda c: c.id)` | **Parametrisation** | One test function → 21 test items named `test_hit_at_k[TC01]`…, which you can run individually with `-k TC05` |
| `retriever` fixture, `scope="session"` | **Session fixture** | One Pinecone/HF client for the whole run, not one per test |
| `retrieve` fixture with `lru_cache` | **Caching** | Later tests (MRR, recall) reuse the same search result, so 1 API call per question |
| `min_score=0.0`, fetch 10 | **Isolate the variable** | L2 measures *ranking*. The MIN_SCORE threshold gets its own tests. |
| `pytest_terminal_summary` hook | **Reporting** | Prints a per-case table plus the aggregate after the run |
| `pytest.skip(..., allow_module_level=True)` | **Graceful skip** | No CSV or no keys → skipped, not crashed |
| `test_eval_metrics.py` | **Test the tests** | A buggy metric gives confident, wrong numbers |
| Assertion message with question, top-k, rank | **Debuggable failures** | A failure tells you what to look at, without re-running anything |

### Step 4: run
From `backend/` with the venv active:
```powershell
python -m pytest                    # unit tests (incl. metric tests)
python -m pytest evals -v           # L2 retrieval suite
python -m pytest evals -k TC05      # a single case
python -m pytest evals -k "TC1"     # TC1x cases
```
Settings for experiments (PowerShell):
```powershell
$env:EVAL_K = "3"; python -m pytest evals         # change k
$env:EVAL_CASES = "..\data\eval\my_sheet.csv"; python -m pytest evals   # another case file
Remove-Item Env:EVAL_K                            # back to the default (5)
```

---

## 3. First run: results

`hit@5 = 21/21 (100%)` in ~17 s. (4 cases have no expected doc and are excluded: TC15–17, TC23.)

```
case  category        rank  top1 score  expected -> top-3 retrieved
TC01  fact               1       0.840  OLLY-HR-003 -> OLLY-HR-003, OLLY-HR-003, OLLY-HR-003
TC05  fact               2       0.548  OLLY-PRD-002/OLLY-FAQ-008 -> OLLY-INT-005, OLLY-PRD-002, OLLY-FAQ-008
TC10  paraphrase         2       0.672  OLLY-WRK-004 -> OLLY-FAQ-008, OLLY-WRK-004, OLLY-WRK-004
TC11  paraphrase         2       0.651  OLLY-PRD-002/OLLY-FAQ-008 -> OLLY-CO-001, OLLY-FAQ-008, OLLY-PRD-002
TC13  multi-hop          3       0.688  OLLY-WRK-004/OLLY-INT-005 -> OLLY-HR-003, OLLY-FAQ-008, OLLY-INT-005
TC18  partial            2       0.699  OLLY-HR-003 -> OLLY-FAQ-008, OLLY-HR-003, OLLY-HR-003
TC20  false-premise      2       0.610  OLLY-PRD-002 -> OLLY-FAQ-008, OLLY-PRD-002, OLLY-FAQ-008
...   (15 cases at rank 1)
hit@5: 21/21 = 100.00%
```

### Reading it
1. **Rank distribution:** 15 cases at rank 1, 5 at rank 2, 1 at rank 3. A pass/fail at k=5 hides this.
   The rank column is what MRR will turn into one number.
2. **The FAQ doc (FAQ-008) often outranks the primary doc.** It repeats facts in short Q&A form, which
   matches question-shaped queries well. That's fine as long as FAQ and primary agree. It also means
   a stale FAQ would win.
3. **TC05 confirms the known weak spot** we saw manually. "How much is the Pro plan?" ranks the intern FAQ
   first, with a low top-1 score (0.548, just above MIN_SCORE 0.50).
4. **TC13 passes, but the result is weaker than it looks.** The question needs *both* WRK-004 (office day) and INT-005
   (stand-up). hit@k accepts *any* expected doc, so a multi-hop case can pass with one half missing.
   We need a **recall** metric (all expected docs present) for multi-hop cases.
5. **The confidential cases (TC21/22) retrieve MKT-006 at rank 1.** Good for retrieval, but it shows
   the leak risk is real: without a role filter, the confidential doc is the top result.

> **Lesson:** a 100% pass rate at a loose threshold says "nothing is broken", not "this is good".
> Tighten the threshold until something fails. That's where you learn something (see the exercise).

---

## 4. Exercise: tighten k until it breaks

Since hit@5 is 100%, lower k one step at a time and watch which cases drop out first.

```powershell
cd backend
foreach ($k in 5,4,3,2,1) {
    $env:EVAL_K = "$k"
    python -m pytest evals -q -p no:cacheprovider | Select-String "hit@|passed|failed"
}
Remove-Item Env:EVAL_K
```

Fill in this table **before** you run it, using only the rank column from the first-run report. Then run
it and check:

| k | Your prediction (hits / 21) | Actual | Cases that failed |
|---|---|---|---|
| 5 | | | |
| 4 | | | |
| 3 | | | |
| 2 | | | |
| 1 | | | |

Questions to answer in your notes:
1. At which k does the first failure appear, and which category is it? Why is that category the most
   fragile?
2. At k=1, what do the failing cases have in common (look at what's at rank 1)?
3. If you set `TOP_K=2` in `.env` to save LLM tokens, which manual test cases would you expect to get
   worse? Check one with `python -m scripts.ask --top-k 2 "<question>"`.
4. hit@k jumps from 1 to 0 when one case drops a rank. Can you think of a metric that would show
   "the right doc moved from rank 1 to rank 2" as a *small* change instead? (That's the next test: MRR.)

<details>
<summary>Answer check (open after running)</summary>

| k | hits | failed |
|---|---|---|
| 5, 4, 3 | 21/21 | none |
| 2 | 20/21 | TC13 (multi-hop) |
| 1 | 15/21 | TC05, TC10, TC11, TC13, TC18, TC20 |

At k=1, rank 1 was taken by a related doc: FAQ-008 (TC10, TC18, TC20), the intern FAQ (TC05), the company overview (TC11) or HR-003 (TC13). The right
information is still close, which is why the LLM answered these correctly at k=5.
</details>

---

## 5. MRR: mean reciprocal rank

### Concept
hit@k only says yes or no. **Reciprocal rank (RR)** gives credit by position:

| First relevant doc at rank | 1 | 2 | 3 | 5 | not in top k |
|---|---|---|---|---|---|
| **RR = 1/rank** | 1.0 | 0.5 | 0.33 | 0.2 | 0 |

**MRR** = the average RR over all cases, from 0 to 1. We compute **MRR@k**: a relevant doc beyond rank k counts as 0,
so the metric covers the same window the LLM sees.

### Implementation
| Where | What |
|---|---|
| [metrics.py](../../backend/evals/metrics.py) | `reciprocal_rank(ranked, expected, k=None)`: builds on `first_relevant_rank`; 0.0 if none found or rank > k |
| [test_retrieval.py](../../backend/evals/test_retrieval.py) | `test_mrr(retrieve)`: loops over all cases, averages the RRs, asserts `mrr >= MRR_THRESHOLD`, prints the 5 worst cases |

Design details:
- **No shared state with `test_hit_at_k`.** It computes its own ranks instead of reading `l2_rows`, so `pytest evals -k mrr` works on
  its own and the test order doesn't matter. The cached `retrieve` fixture means this costs no extra API calls.
- **Not parametrised.** MRR is one number for the whole set (see "Why one aggregate test?" below).

### Choosing the threshold
Baseline from the first run: 15 cases at rank 1, 5 at rank 2, 1 at rank 3.

```
MRR@5 = (15×1 + 5×0.5 + 1×0.333) / 21 = 17.83 / 21 ≈ 0.849
```
- Setting it **exactly at the baseline** fails as soon as one case moves by a single rank, so the test is flaky.
- Setting it **too low** means it never fails.
- **Baseline minus a margin:** one rank-1 → rank-2 slip costs 0.5 / 21 ≈ 0.024. **`MRR_THRESHOLD = 0.80`** tolerates about 2 such
  slips. Re-baseline (and update the comment) after deliberate changes such as a new chunker or embedding model.

### Run and result
```powershell
python -m pytest evals -k mrr -s      # -s shows the printed MRR + worst cases
python -m pytest evals -v             # hit@k + MRR together: 22 passed
```
```
MRR@5: 0.849  (threshold 0.8)
worst: TC13=0.33, TC05=0.50, TC10=0.50, TC11=0.50, TC18=0.50
```
Reading it: hit@5 says retrieval is perfect, but MRR at 0.849 shows that 6 of the 21 cases don't have the right doc at rank 1. The
"worst" list says where to start: TC13 (multi-hop), then the cases where FAQ-008 or an overview doc outranks the primary doc.

Try `$env:EVAL_K = "1"; python -m pytest evals -k mrr -s`. MRR@1 = 15/21 ≈ 0.714, which equals hit@1, because at k=1 every RR
is either 1 or 0. It fails the 0.80 gate, as expected, because the threshold was set for k=5.

### Why one aggregate test?
MRR is a property of the **whole test set**, not of one question, and a test should assert what the metric measures.

**1. A per-case MRR test is just hit@k under another name.**

| Per-case assertion | What it actually checks |
|---|---|
| `rr == 1.0` | rank 1, which is **hit@1** |
| `rr >= 0.5` | rank ≤ 2, which is **hit@2** |
| `rr > 0` | rank ≤ k, which is **hit@k** (already tested) |

The *mean* is what makes MRR a separate metric.

**2. Averaging tolerates small slips but catches a broad drop.** One case slipping from rank 1 to 2 is usually harmless, because
the chunk is still in the LLM's top 5. Many cases each slipping a little (a new chunker, a new embedding model) is a real regression,
and every per-case hit@5 test still passes:
```
           before   after a change
TC01..15   rank 1   rank 2        hit@5: 21/21 -> 21/21  (no alarm)
                                  MRR:   0.85  -> 0.49   (alarm)
```

**3. It's a quality gate, not a unit check.**

| | Per-case tests (`test_hit_at_k[TC05]`) | Aggregate test (`test_mrr`) |
|---|---|---|
| Question | "Is this case broken?" | "Is the system good enough?" |
| Fails when | one specific case breaks | overall quality drops below the bar |
| Use | debugging: points at the case | release gate: tells you whether to ship |
| Threshold | binary (in top k or not) | a number taken from the baseline (0.80) |

The failure message still lists the worst cases, so it points you at the per-case detail.

**When a per-case RR *is* useful:**
- **for reporting**, e.g. an RR column in the report table;
- **for a must-be-first requirement on specific P1 cases**, written as a hit@1 test for those cases;
- **by category**, e.g. MRR for multi-hop vs fact, which is still an aggregate, just over a subset.

> The same pattern applies to RAGAS later: faithfulness is scored per case, but you **gate on the mean** (e.g. ≥ 0.85) and
> use the per-case scores to find out why.

---

## 6. Next tests (L2 backlog)
- [x] **MRR** (mean reciprocal rank), see §5.
- [ ] **Doc recall@k** for multi-hop: every expected doc must be in the top-k (catches TC13).
- [ ] **Threshold tests**: negative cases score below MIN_SCORE; positive cases above it.
- [ ] **Save each run** to `data/eval/runs/` with its config, and compare with a baseline.
