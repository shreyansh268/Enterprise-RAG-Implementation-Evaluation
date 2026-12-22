# Enterprise RAG — Company Knowledge Assistant

A Retrieval-Augmented Generation (RAG) chat assistant that answers employee questions
about leave and HR policies, product info and marketing material, using the company's own documents,
with citations.

> Learning project. Phase 1 builds the RAG app; Phase 2 evaluates it with [RAGAS](https://docs.ragas.io).
> Concept notes for each build step are in [`docs/learning/`](docs/learning/).

## Stack
| Layer | Choice |
|---|---|
| Embeddings | `BAAI/bge-base-en-v1.5` via Hugging Face Inference API (768-dim) |
| LLM | `openai/gpt-oss-20b` via Hugging Face router (OpenAI-compatible) |
| Vector DB | Pinecone (free Starter tier) |
| Backend | FastAPI (Python 3.11+) |
| Frontend | Next.js (App Router, Tailwind) |

## Quick start
```bash
# 1. Configure
cp .env.example .env            # add HF_TOKEN and PINECONE_API_KEY

# 2. Backend
cd backend
python -m venv .venv
.venv/Scripts/activate          # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
python -m scripts.smoke_test    # checks HF embeddings, LLM and Pinecone

# 3. Ingest documents (put them in data/docs/ first)
python -m scripts.ingest         # load → chunk → embed → Pinecone, with visual explanation
```

### Ingest options
| Command | What it does |
|---|---|
| `python -m scripts.ingest` | Full run with step-by-step visualisation |
| `python -m scripts.ingest --dry-run` | Load, chunk and embed only; nothing is written to Pinecone |
| `python -m scripts.ingest --reset` | Wipe the namespace first (use after changing chunking or the model) |
| `python -m scripts.ingest --query "Who handles POSH complaints?"` | Your own question for the similarity demo |
| `python -m scripts.ingest --quiet` | Minimal output |

### Ask questions from the terminal
| Command | What it does |
|---|---|
| `python -m scripts.ask "How many leave days does an intern get?"` | Shows retrieve → prompt → streamed answer → citations |
| `python -m scripts.ask` | Interactive mode |
| `python -m scripts.ask "..." --full-prompt` | Print the complete prompt sent to the LLM |
| `python -m scripts.ask "..." --top-k 3 --min-score 0.6` | Experiment with retrieval settings |
| `python -m scripts.ask "..." --exclude-confidential` | Metadata filter: skip confidential docs |
| `python -m scripts.ask "..." --quiet` | Answer only |

### Tests
Test layers:

| Layer | What it checks | How |
|---|---|---|
| L1 | chunker, prompt, metrics | unit tests, offline |
| L2 | retrieval: hit@k, MRR, section recall, MIN_SCORE threshold | rules, no LLM |
| L3 | answers: refusals, required / forbidden facts, citations | rules on generated answers |
| L4 | grounding, relevancy, correctness, context quality | LLM judge: RAGAS (gated) or DeepEval (second opinion) |

Datasets (all gitignored: they contain company facts):

| Dataset | Cases | Use |
|---|---|---|
| `gold` | 25, written and labelled by a person | release gates, judge calibration |
| `silver` | 100: each gold question reworded 4 ways (`python -m evals.synth`) | wide regression |
| `prod` | 30: real-user wording plus 5 high-risk gold questions (`python -m evals.synth --prod`) | production drift monitoring |

From `backend/`, with the venv active: `python -m evals <layer> [gold|silver|prod] [extra pytest options]`
```bash
python -m evals unit                 # L1 unit tests, offline
python -m evals l2                   # L2 retrieval (gold)
python -m evals l3 silver            # L3 answer rules (silver)
python -m evals l4                   # L4 RAGAS judge (reuses saved answers + scores)
python -m evals l4-deepeval          # L4 DeepEval on the same answers (pip install -r requirements-deepeval.txt)
python -m evals l4 --rescore         # judge again; --regenerate for new answers; --judge llama70b for another judge

python -m evals check gold           # full check: L2 + L3 + L4 (fresh answers) + regression gates vs the baselines
python -m evals prod                 # the same for the production set (drift monitoring)

python -m evals judges               # judge aliases + current judge config
python -m evals compare-judges       # judges on the same answers
python -m evals compare-frameworks   # DeepEval vs RAGAS vs the manual verdicts
python -m evals.calibrate            # RAGAS judge vs the manual verdicts
```
Each command prints the full pytest command it runs, and every eval run ends with a "Run summary"
(dataset, what was generated / judged / reused, time).

### CI pipelines
The repo is public, so in every pipeline:
- the test cases come from secrets;
- pytest output, which holds questions and answers, is never printed or uploaded;
- only metric numbers and case ids reach the logs.

| Workflow | Trigger | Runs | Gate |
|---|---|---|---|
| [l2_l3_gold_silver_regression](.github/workflows/l2_l3_gold_silver_regression.yml) | every push | L2 + L3 on gold and silver | vs `backend/evals/baselines/{gold,silver}.json` |
| [l4_ragas_gold_silver_regression](.github/workflows/l4_ragas_gold_silver_regression.yml) | manual | L4 RAGAS on fresh answers | vs `l4_{gold,silver}.json` |
| [l4_deepeval_gold_silver](.github/workflows/l4_deepeval_gold_silver.yml) | manual | L4 DeepEval on fresh answers | judge reliability only |
| [prod_drift_monitoring](.github/workflows/prod_drift_monitoring.yml) | manual | `python -m evals prod` | vs `prod.json` + `l4_prod.json` |

Testing docs:
- **Strategy and manual testing:** [test strategy](docs/testing/test-strategy.md) · [manual testing guide](docs/testing/manual-testing-guide.md)
- **Automation:** [setup & first run](docs/testing/automation-setup-and-first-run.md) · [L3 answer rules](docs/testing/automation-l3-answer-rules.md) · [L4 RAGAS judge](docs/testing/automation-l4-ragas.md) · [L4 DeepEval layer](docs/testing/automation-l4-deepeval.md) · [silver regression set](docs/testing/automation-silver-regression.md)
- **CI:** [L2/L3 gate](docs/testing/ci-eval-regression.md) · [L4 RAGAS gate](docs/testing/ci-l4-ragas-regression.md) · [production drift monitoring](docs/testing/production-drift-monitoring.md)
- **Frameworks and findings:** [DeepEval vs RAGAS](docs/testing/deepeval-vs-ragas.md) · [RAGAS limitations](docs/testing/ragas-limitations.md) · [system improvements](docs/testing/system-improvements.md)

_(More sections are added as the build progresses.)_
