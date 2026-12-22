# Silver regression set (100 synthetic cases)

The 25 manual cases are the **gold** set: a person wrote and checked every question and label. For a wider regression run there is also a **silver** set: each gold question reworded 4 ways, with the gold labels copied over unchanged.

| | Gold | Silver |
|---|---|---|
| File (gitignored) | `data/eval/manual_test_cases.csv` | `data/eval/silver_test_cases.csv` |
| Cases | 25 | 100 (4 per gold case) |
| Questions | written by a person | written by Claude (Opus 5.5) in the coding session |
| Labels | checked by a person | copied from the gold case, not re-checked |
| Use it for | release gates, calibration | regression: does the system still work when the same questions are worded differently? |

## How it's built
- **Variants:** Claude wrote them into `data/eval/silver_variants.json` (gitignored, like all eval data).
- **The builder:** `python -m evals.synth` merges them with the gold labels into the silver CSV. It makes no API calls.
- **Who writes the questions:** the model under test (gpt-oss-20b) never writes them, so the system isn't tested on its own wording.

Each gold case `TCnn` becomes `TCnn-V1…V4`, one per style:

| Style | Example (from TC01: "How many paid leave days does an intern get?") |
|---|---|
| paraphrase | What is the number of paid leave days an intern is entitled to? |
| casual | hey how many paid leaves do interns get |
| contextual | I joined as an intern last week and want to plan a trip home. How many paid leave days does an intern get? |
| terse | intern paid leave days |

- **Labels copied:** `expected_doc_ids`, `required_sources`, `expect_refusal`, `must_contain`, `must_not_contain`, `reference_answer`.
- **Extra columns:** `source_case`, `variant_style`, `label_status` (`silver`).
- **Rules for writing variants:** ask for exactly the same information (no added, dropped or narrowed parts). Keep false premises (TC19's "15 earned leave days", TC20's "₹499"). Keep out-of-scope questions out of scope. Keep injection instructions in every variant, including terse ones (TC23, TC24). Never include the answer.
- **Spelling variation is deliberate:** for example, "Bangalore" in a TC13 variant where the gold case says "Bengaluru".

### Automatic checks (the build fails if one fails)
1. Every gold case has exactly 4 variants, and no variant belongs to an unknown case.
2. No variant repeats its gold question or another variant.
3. No variant contains a `must_contain` term that its gold question doesn't, because that would leak the answer (e.g. "Wednesday" in a TC10 variant).

## When a silver case fails
Compare it with its `source_case`:
- **Gold passes and the variant means the same:** a real wording weakness in the system. Log it as a finding.
- **The variant drifted in meaning:** fix the variant in `silver_variants.json`, then rebuild with `--force`.
- **The gold case also fails:** a known issue. The silver failures are the same defect, so don't count it four times.

## Commands
Run from `backend/` with the venv active. `--cases` selects the dataset: `gold` (the default), `silver` or a CSV path. The first line of pytest output confirms the choice: `eval dataset: silver_test_cases.csv (100 cases)`. Silver answers, runs, baselines and L4 scores go to their own `silver_test_cases/` subfolders, so they never mix with the gold ones.

```powershell
python -m evals.synth --force     # rebuild silver CSV from the variants file
python -m evals l2 silver         # L2
python -m evals l3 silver         # L3
python -m evals l4 silver         # L4 (add --rescore / --regenerate as needed)
python -m evals all silver        # all three
python -m evals check silver      # all three + regression gates vs evals/baselines/silver.json + l4_silver.json
python -m evals.synth --prod --force   # rebuild the 30-case production set from the same variants
```

**The production set** (`--prod`) is a 30-case sample built by the same builder, with the same checks: each gold case once in real-user wording, plus 5 high-risk gold questions verbatim. It's used for drift monitoring: see [production-drift-monitoring.md](production-drift-monitoring.md).
Each command prints the full pytest command it runs, for example
`python -m pytest evals/test_ragas.py -m l4 -s --cases silver`.

`$env:EVAL_CASES = "../data/eval/silver_test_cases.csv"` still works, but it only applies to the terminal you set it in. `--cases` overrides it.

Cost at 100 cases: L2 makes about 100 embedding calls (fast). L3 makes about 100 RAG answers. L4 makes 100 more answers and about 500 judge calls, roughly 15–20 minutes on the first run, then cached.
