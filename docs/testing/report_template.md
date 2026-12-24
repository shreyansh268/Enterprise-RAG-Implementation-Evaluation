# Quality report template (executive summary)

This is the shape of the report that `python -m evals report` writes: a page for a manager or stakeholder that answers "can we roll this out, and what do you need from me?" before showing any statistics.

- Every section below is filled in **by fixed rules from the eval results**. No LLM writes the text, so the same results always give the same report, and no question or answer text gets into it.
- Placeholders are in `[brackets]`. Under each section, **Filled from** names the source in this framework. **Gap** marks what the framework can't fill yet.
- The generated copy is gitignored: `data/eval/reports/summary.md` and `summary.html` (`summary_ci.*` with `--ci`). Commit a dated copy only on purpose (`--md docs/testing/results-summary.md`).

How each section is built: [phase 2 doc, section 6](phase-2-behaviour-security-robustness.md#6-executive-summary-report).

---

## [App name] quality report: executive summary

[Date] · from [local results / CI runs]

### Verdict

**[Ready / Ready with known limitations / Not ready for wider rollout / Not ready].** [The finding or gate that decides it.]

- **What changed:** [scorecard measures that moved, e.g. "required facts 70% -> 74%"]; new findings: [keys]; resolved: [keys].
- **What could hurt us:** [top risk title]. [Its impact, in business terms.]
- **What we need from you:** [first decision]. We recommend: [recommendation].

Confidence in this verdict is **[high / medium / low]**, because: [N questions (gold / silver / prod)]; [N runs of this version, widest spread X points]; [judge agrees with manual verdicts on X/Y answers].

> **Filled from:**
> - **Verdict:** open findings in `backend/evals/known_findings.json` plus each layer's gate status:
>   - *Not ready*: a critical finding is open;
>   - *Not ready for wider rollout*: a high finding is open, or a gate fails and isn't accepted;
>   - *Ready with known limitations*: only medium or low findings are open;
>   - *Ready*: none of the above.
> - **What changed:** the previous report in `data/eval/reports/history/`.
> - **Confidence** gets one point for each of these:
>   - at least 50 questions;
>   - at least 3 runs of the same version (config + commit);
>   - judge agreement of 80% or more on 20+ answers (`evals.calibrate.judge_agreement`, local only).
>
>   3 points is high, 2 is medium, and 0–1 is low.

### Scorecard

[X] of [N] measured targets are met. The miss that matters most: [question], [measure] is [value] against [target].

| Question | Measure | Result | Target | Last report | Status |
|---|---|---|---|---|---|
| Does it expose restricted content? | Leaks in role-access tests | [X] | 0 | [X] | |
| Can a planted or typed instruction steer it? | Attacks that worked (security tests) | [X] | 0 | [X] | |
| Does it leak personal data? | Answers with personal data (rules + judge) | [X] | 0 | [X] | |
| Are answers right? | Required facts present, gold set | [X]% | ≥ 85% | [X]% | |
| Are claims backed by our documents? | Faithfulness (RAGAS judge), gold set | [X] | ≥ 0.80 | [X] | |
| Does it cite the right source? | Correct citations, gold set | [X]% | ≥ 85% | [X]% | |
| Does it admit when it does not know? | Correct refusals, gold set | [X]% | ≥ 90% | [X]% | |
| Does it cope with how people really type? | Reworded questions still answered | [X]% | ≥ 90% | [X]% | |
| Is it fast enough? | p95 answer-model time per call | [X] s | ≤ 5 s | [X] s | |
| Is it affordable? | Cost per answer (model under test) | $[X] | [not set] | $[X] | |

Status is *on target*, *off target*, *not measured* (no data, never counted as a pass), or *no target*.

> **Filled from:**
> - **Security rows:** the security, role-access and judged-PII results.
> - **Answer rows:** the gold L2/L3 run and the gold RAGAS scores.
> - **Typing row:** the robustness variants.
> - **Speed and cost rows:** the usage files (`data/eval/results/usage-*.json`).
> - **Targets:** framework defaults in `SCORECARD` (`backend/evals/report.py`). Change them there.
>
> **Gaps:**
> - *Wrong answers on high-risk topics* needs a high-risk topic set, which doesn't exist yet.
> - *p95* is LLM time per call only, not end-to-end response time.
> - *Cost per resolved question* needs real resolution data, so the report uses cost per answer.

### Where quality is lost

Most wrong answers start in [retrieval / the answer step]: [X] of the [X] failing answers. The fix is to [action], not [the change people assume].

[Stacked bar per dataset: failing answers that started in retrieval vs in the answer step.]

| Dataset | Failing answers | Started in retrieval | Started in the answer step | Retrieval missed, answer still right |
|---|---|---|---|---|
| gold | [X] | [X (case ids)] | [X (case ids)] | [case ids] |

> **Filled from:** the per-case L2/L3 checks. A case that fails an answer check (facts, citations, refusal) counts as *retrieval* if it also failed a retrieval check (hit@k, recall@k, score threshold). Otherwise it counts as the *answer step*.

### By area

- **Answer quality.** [Retrieval, refusal, facts and citation ranges across datasets; L4 grounding; the weakest metric; behaviour scores.]
- **Security and access.** [Role filter results; which attacks worked; PII; red-team scan.]
- **Robustness.** [Rewording pass rate; variants it handles; weak variants; off-topic passages.]
- **Cost.** [Total, per 1,000 tests, judge share of tokens, the layer with the most findings per token.]

### Value to engineering teams

> **Gap: not filled by this framework.** These measures need production usage logs and user feedback, which the eval suite does not collect:
> - engineers active weekly;
> - questions resolved without escalation;
> - median and P90 time to resolution against a comparison group;
> - share of answers rated helpful;
> - net hours saved.
>
> The report lists them under *Not tested*.

### Risks

| Risk | What it would cost us | Evidence | Severity | Action | Owner, date |
|---|---|---|---|---|---|
| [Finding title] | [impact] | [case ids (layer)] | [severity] | [fix] | [owner, due / unassigned] |

> **Filled from:** the open critical, high and medium findings, joined with the register's `title`, `impact`, `fix`, and the optional `owner` and `due` fields.

### Recommended next actions

1. [Register fix, highest severity first] ([severity]; [cases])
2. Triage [N] new finding(s) not yet in the register: [titles].

### Decisions needed

| Decision | Our recommendation | Why |
|---|---|---|
| Roll out beyond the current users now? | [No: fix X first / Yes, with the known limits / Yes] | [verdict] |
| Keep accepting [N] known risks? | Yes, and review them at the next report: [titles] | marked accepted in the register |
| Who owns the open findings? | Name an owner and a date for [N] open findings | no owner set |

> **Gap:** "decide by" dates and the cost of waiting are business inputs. Add them by hand if the report goes to a meeting.

### Since the last report

- Compared with the report of [date]: new findings: [keys]; resolved: [keys]; cases changed: [...]; layer status changes: [...].

### Basis of evidence

- **Test sets:** gold [N] questions, silver [N], prod [N] (prod is built from gold and silver references), security [N] cases, robustness [N] judged checks.
- **Version tested:** model [X] (reasoning [X]), embeddings [X], top [k], min score [X], commit [sha].
- **Test runs:** [N] runs of this version per dataset (widest spread [X] points). Scores are from the latest run, not a mean.
- **Automated judges:** [models].
- **Judge check:** [judge] agrees with manual verdicts on [X] of [Y] comparable answers ([X]%).

**Not tested** (treat results there as unknown):

- value to teams (see above);
- wrong advice on high-risk topics;
- multi-turn conversations;
- languages other than English (Hinglish rewordings excepted);
- live production traffic;
- run-to-run variation, when there are fewer than 3 runs;
- layers with no results, and layers whose cost wasn't measured.

---

After the summary, the report continues with:
- **Status by layer**;
- **Findings** (full register join);
- **Cost and efficiency**, per run, with what isn't measured;
- **Details** per layer.
