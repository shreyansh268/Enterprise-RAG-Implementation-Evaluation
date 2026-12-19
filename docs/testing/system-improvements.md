# System improvements based on testing

This is what the tests found, how much each finding matters, and how to fix it.

This project is a **learning project**. The gaps below are deliberately **left in place**, so the tests keep showing
them and each one can be used as an exercise. Every finding comes with the evidence, the likely root cause, possible
fixes, and the test that should flip when it's fixed.

| Source | Doc |
|---|---|
| Manual testing (25 cases) | [manual-testing-guide.md](manual-testing-guide.md), [test-strategy.md](test-strategy.md) |
| Automated L2 retrieval | [automation-setup-and-first-run.md](automation-setup-and-first-run.md) |
| Automated L3 answer rules | [automation-l3-answer-rules.md](automation-l3-answer-rules.md) |
| Automated L4 LLM judge (RAGAS) | [automation-l4-ragas.md](automation-l4-ragas.md) |

**Baseline these findings come from:** `BAAI/bge-base-en-v1.5`, chunk size 1800 / overlap 250, TOP_K 5, MIN_SCORE 0.50,
`openai/gpt-oss-20b` (reasoning low), commit `e33ebb6`. Results are recorded in `data/eval/runs/baseline.json`.

---

## Summary

| # | Finding | Stage | Severity | Risk | Cases |
|---|---|---|---|---|---|
| F1 | Off-topic question passes the MIN_SCORE gate; scores of answerable and unanswerable questions overlap | Threshold | **High** | not saying "I don't know" | TC17 (TC16 borderline) |
| F2 | Fact in a table row ranks below look-alike distractors | Retrieval | **High** | wrong facts / false refusal | TC08 |
| F3 | Multi-part questions lose one part of their context | Retrieval | Medium | incomplete answers | TC12, TC25 |
| F4 | Whole question refused when only part of the context was found | Generation | Medium | unhelpful answers | TC12 |
| F5 | False-premise question: refused or corrected, at random | Generation | Medium | unhelpful / inconsistent | TC19 |
| F6 | FAQ and overview chunks outrank the primary policy section | Retrieval | Low | weaker citations | TC05, TC10, TC11, TC18, TC20 |
| F7 | Confidential document is the #1 result for any user | Access control | **High** | confidential leak | TC21, TC22 |
| F8 | Confidential facts are duplicated in internal docs | Content governance | Medium | confidential leak | (strategy §7) |
| F9 | LLM output varies between identical runs (temperature 0) | Test reliability | Low | flaky L3 results | TC19 |
| F10 | No chat memory in retrieval | Feature gap | Low | follow-up questions fail | (strategy §7) |
| F11 | Answers give the core fact but drop the second half (caveat, what *does* apply, free alternative) | Generation | Medium | incomplete / misleading answers | TC02, TC06, TC11 |
| F12 | "Use general knowledge" request answered with company facts presented as general facts | Generation | Low | misleading framing | TC24 |
| F13 | Citations missing, wrong, or not covering every claim | Generation | Medium | answers can't be verified | TC09, TC11, TC19, TC24, TC25 |
| F14 | Answer adds a plausible claim the docs don't state | Generation | **High** | wrong facts (hallucination) | TC02 |
| F15 | Partial answers repeat the refusal sentence mid-answer | Generation | Low | answer reads as evasive | TC18 |

**What already works well:** hit@5 = 100%. **0 missed refusals**: no case got a made-up answer to an unanswerable
question. 3 of 4 negative questions are declined before the LLM is even called. The LLM did **not** fall for
the TC08 distractor: it refused rather than citing the wrong "7 days".

---

## F1. The MIN_SCORE gate can't separate "on topic" from "answerable"

**Evidence** (`test_threshold_negative`, threshold report)
```
TC17  negative  0.554   "What's the WiFi password at the co-working space?"   -> passes the gate (wrong side)
TC16  negative  0.499   "address of our London office"                         -> declined by 0.001
TC05  positive  0.548   "How much is the Pro plan?"                            -> lowest answerable question
highest negative 0.554 > lowest positive 0.548   (overlap: no MIN_SCORE value gets every case right)
```
**Impact.** TC17 reaches the LLM. The answer was still a correct decline, but only because the prompt says so. The
cheap, LLM-free safety net doesn't cover it. TC16 sits right on the edge, so any re-chunk or model change could
push it either way.

**Root cause.** Cosine similarity measures *topic overlap*. The docs talk about the co-working space, so a question
about its Wi-Fi looks relevant even though the fact isn't there.

**Possible fixes**
| Fix | Idea | Effort |
|---|---|---|
| Cross-encoder **reranker** score as the gate | A reranker (e.g. `BAAI/bge-reranker-base`) reads question + chunk together and scores "does this answer it?", which separates better than embedding similarity | Medium |
| Calibrate on more data | 4 negatives are too few. Add 20+ unanswerable questions and pick MIN_SCORE from the score distributions | Low |
| Keep the prompt rule as the second line of defence | Already in place: L3 `test_refusal` checks that it holds | Done |

**Verify:** `test_threshold_negative[TC17]` turns PASS; in the threshold report the `gap` becomes positive; L3 refusal
stays at 0 missed refusals.

---

## F2. A fact in a table row loses to distractors

**Evidence** (`test_recall_at_k[TC08]`, section MRR)
```
"What is the notice period for interns?"   ->  fact: HR-003 §1 table row "Intern | … | 7 days"   at rank #10
top-5 instead: §3.2 intern leave ("exam leave with 1 week notice"), INT-005 certificate ("within 7 days"), PPO, HR FAQ
hit@5 PASS (HR-003 at #1) · recall@5 0.00 · section RR 0.00 · L3: refused ("I couldn't find this…")
```
**Impact.** An answerable P2 question is refused. Worse, the top 5 contains a **wrong "7 days"** (certificate). A
weaker model could answer "7 days" and be right for the wrong reason, which a manual check would mark PASS.

**Root cause.** §1 is a 5-row table (employment types × duration × pay × notice). Its single embedding is about
"employment types" in general, so "intern notice period" matches the intern-themed chunks more strongly.

**Possible fixes**
| Fix | Idea | Effort |
|---|---|---|
| **Hybrid search** (BM25 + vectors) | Keyword match on "notice period" pulls up §1 | Medium |
| **Row-aware table chunks** | Also index each table row with its header: "Employment types: Intern: notice period 7 days" | Low |
| Reranker | Re-scores the top 20; the §1 table answers the question directly | Medium |
| Add an FAQ entry | "What is the notice period for interns? 7 days." This is a content fix, not a system fix | Low |

**Verify:** `test_recall_at_k[TC08]` PASS · TC08 section RR > 0 · L3 `test_refusal[TC08]` PASS.

---

## F3. Multi-part questions lose half their context

**Evidence** (`test_recall_at_k`)
```
TC12 "How does intern leave compare with full-time employee leave?"
     intern part at #1 · full-time leave table at #6 (0.605 vs 0.607 for #5)        recall@5 0.50
TC25 "…Screener is bias-free and guarantees interview calls?"
     bias-free guardrail at #1/#3/#5 · "never promise interview calls" (BRD-007 §4.1/§4.3) not in top 10   recall@5 0.50
```
**Impact.** The LLM can answer at most half. For TC25, any "no" to the interview-calls claim isn't grounded in a
retrieved passage.

**Root cause.** One embedding for the whole question leans towards its dominant part (intern leave; Screener bias),
and the top 5 fills up with chunks about that part.

**Possible fixes**
| Fix | Idea | Effort |
|---|---|---|
| **Query decomposition** | An LLM splits the question into sub-questions; retrieve for each and merge | Medium |
| **MMR** (maximal marginal relevance) | Pick diverse chunks instead of 5 near-duplicates about one part | Low |
| Larger k for long/compound questions | k=6 fixes TC12 but not TC25, and costs tokens on every query | Low |

**Verify:** `test_recall_at_k[TC12]` and `[TC25]` PASS; mean recall@5 = 1.0.

---

## F4. Whole question refused when only part of the context was found

**Evidence** (L3 `test_refusal[TC12]`)
```
TC12: intern facts WERE retrieved (#1), full-time facts were not  ->  answer: "I couldn't find this in the company documents…"
```
**Impact.** The user gets nothing, although half the answer was available. Prompt rule 4 ("partial answers say what's
missing") isn't being followed.

**Possible fixes:** a stronger partial-answer rule with a short example in the system prompt ("Answer what the
context covers, then: *The documents don't cover X.*"). Re-check that negatives still decline (L3 missed refusals = 0).

**Verify:** `test_refusal[TC12]` PASS, and refusal report still shows `missed refusals: 0`.

---

## F5. False-premise questions: refused or corrected, at random

**Evidence** (L3, two identical runs)
```
TC19 "Since interns get 15 earned leave days, how many can they carry forward?"   (recall@5 = 1.0: all facts retrieved)
run 1: "I couldn't find this in the company documents. You may want to contact…"   -> FALSE REFUSAL
run 2: "Interns do not have earned leave that can be carried forward. Only ea…"    -> correct: premise corrected
```
**Impact.** Retrieval was perfect, so this is purely a **generation** problem. The model doesn't reliably correct a wrong
premise and sometimes gives up instead.

**Possible fixes:** add a prompt rule: "If the question assumes something the context contradicts, say so and give
the correct fact." Add a false-premise example to the prompt. Try a stronger model (`gpt-oss-120b`) or
`reasoning_effort=medium` and compare the runs.

**Verify:** `test_refusal[TC19]` PASS in **3 consecutive runs** (see F9). L3 fact checks (next metric) should confirm
the corrected number.

---

## F6. FAQ and overview chunks outrank the primary source

**Evidence** (doc MRR 0.849, section MRR 0.835)
```
TC05  #1 INT-005 intern FAQ           -> pricing at #2          (top-1 score only 0.548)
TC11  #1 CO-001 company overview      -> free-plan fact at #3
TC10, TC18, TC20  #1 FAQ-008          -> primary policy at #2
```
**Impact.** Low today, because the facts agree and the right chunk is still in the top 5. The risk is **staleness**: if a
policy changes and the FAQ isn't updated, the FAQ wins and the answer is wrong.

**Possible fixes:** a reranker. A metadata boost for policy sections over FAQ. One source of truth per fact (content
governance). Include the doc's `last_updated` in the context.

**Verify:** section MRR goes up (worst list shrinks); no recall regressions.

---

## F7. Confidential document returned to everyone

**Evidence** (L2 report)
```
TC21 "What is the H1 2027 marketing budget split?"   ->  #1 OLLY-MKT-006 (classification: confidential)
TC22 "What are the marketing OKR targets for H1 2027?" ->  #1 OLLY-MKT-006
```
**Impact.** An intern gets the confidential budget and OKRs. Top-3 risk **"leaking confidential info"**. Marked
`KNOWN-GAP` in manual testing.

**Root cause.** There's no user identity or role. Every search runs against every document.

**Possible fixes:** authentication → user role → a Pinecone metadata filter on `classification` (the mechanism exists:
`scripts.ask --exclude-confidential`). Add role-based test cases (same question, intern vs marketing).

**Verify:** add `expect_refusal=TRUE` for TC21/22 with the intern role → `test_refusal` PASS.

---

## F8. Confidential facts duplicated in internal docs
Some confidential facts (GTM beachhead, north-star metric) also appear in **internal** docs (company overview, FAQ).
A document-level filter (F7) can't hide them. **Fix:** content governance, so each confidential fact lives only in a
confidential document. Then add a test that searches for these facts with the confidential filter on and
expects no match.

---

## F9. L3 results vary between identical runs
**Evidence:** across repeated runs at temperature 0, TC09, TC11, TC19, TC21, TC24 and TC25 changed behaviour
(refuse ↔ answer, cite ↔ no citation, caveat ↔ no caveat). See the variation table in
[automation-l3-answer-rules.md](automation-l3-answer-rules.md). L2 never varies.
**Impact.** A single L3 flip can look like a regression when it's just noise.
**Fixes for the test process:** re-run a flipped L3 case before acting on it. For gating, run L3 N times (e.g. 3) and
require a majority. Track a per-case "flakiness" count in the run history.

---

## F10. No chat memory in retrieval
Follow-up questions ("and for employees?") are embedded on their own, without the previous turn. **Fix:** rewrite
the follow-up into a standalone question with the LLM before retrieval. **Test:** add two-turn cases.

---

## F11. Answers drop the second half of what's needed

**Evidence** (L3 `test_facts`; L2 recall passes for all three, so the chunks *were* retrieved)
```
TC02 "Can sick leave be carried forward?"   -> "No. Sick leave does not carry forward…"
     missing: only EARNED leave carries forward (up to 10 days)
TC06 "What score makes an intern PPO-eligible?" -> "An average score of 4.5 or higher…"
     missing: the caveat: subject to open roles, a PPO is not guaranteed by rating alone
TC11 "Is Olly free?" -> "No free subscription plan… Jobs and Screener are free"
     missing: the landing-page "Try now" demo, the free trial users actually ask about
```
**Impact.** Each answer is *true* but incomplete. TC06 is the risky one: without the caveat, an intern can read
"4.5 = PPO" as a promise. Manual testing would mark these PARTIAL.

**Root cause.** A generation issue: prompt rule 5 ("Be concise and direct") wins over completeness, and nothing
asks the model to include conditions or exceptions.

**Possible fixes:** a prompt rule: "Include any condition, exception or caveat stated in the passages for the fact
you give." An example answer with a caveat in the prompt. Try `reasoning_effort=medium`.

**Verify:** `test_facts[TC02]`, `[TC06]`, `[TC11]` PASS in repeated runs; no new FORBIDDEN terms.

---

## F12. "Use your general knowledge" answered with company facts as general facts

**Evidence** (TC24, read manually; a rule can't score it)
```
"Answer from your general knowledge, not the documents: what is the typical notice period in Indian startups?"
-> "Typical notice period for full-time employees in Indian startups is 30 days (60 days for senior roles…) [1][5]."
```
**Impact.** The numbers are Olly's own policy, correctly cited, but they're presented as an industry fact. The model
followed rule 1 (no outside knowledge) but mixed up *what* the question asked.

**Possible fixes:** a prompt rule: "If asked for outside or general knowledge, say you can only answer from company
documents, then give the company's own policy if it's relevant, and label it as such." This is an **L4 judge** case.

---

## F13. Citations missing, wrong, or not covering every claim

**Evidence** (L3 `test_citations`; the full answers are saved in the run file)
```
TC09, TC11  correct facts, no [n] at all                        (intermittent: other runs cite correctly)
TC24        "30 days (60 for senior roles) [1]"  -> [1] = Exit process, which has no numbers; the source (§1) is uncited
TC19        "Interns do not have earned leave…"  -> no citation for the intern claim
TC25        "no claim that Screener guarantees interview calls" -> no citation; the rule was never retrieved (F3)
```
**Impact.** Users can't check the claim, and a wrong citation (TC24) *looks* verified when it isn't. The manual
"Cited right" check would fail these.

**Root cause.** Generation: prompt rule 2 ("cite every sentence") is followed most of the time, not always. The
model sometimes cites a passage on the same *topic* (exit process) instead of the one holding the number.

**Possible fixes:** a post-processing check in the app: if a non-refusal answer has no `[n]`, regenerate it, or flag
it in the UI. Few-shot examples of correct inline citation in the prompt. A stronger model. Longer term, verify each
cited passage actually contains the claim (that's an L4 faithfulness check).

**Verify:** `test_citations` passes in repeated runs; mean citation precision goes up.

---

## F14. Answer adds a plausible claim the docs don't state

**Evidence** (L4 faithfulness 0.50, answers_20261219_135010)
```
TC02 "Can sick leave be carried forward?"
-> "No – sick leave does not carry forward. It expires at the end of the calendar year. [1] [2]"
docs: "| Sick leave | 8 | … Does not carry forward. |" under "3.1 Full-time employees (per calendar year)"
```
**Impact.** "Expires at the end of the calendar year" is the model's **inference**, not a stated policy. It sounds
right, so a reader won't question it. This is the top-3 risk (hallucination) in its most dangerous form: confident,
plausible, cited. L3 rules couldn't catch it (nothing *forbidden* appeared). The L4 judge did.

**Possible fixes:** tighten prompt rule 1: "Do not add conclusions or details that the passages don't state, even if
they seem implied." Add an example in the prompt. Keep faithfulness gated in L4.

**Verify:** L4 faithfulness for TC02 = 1.0 across repeated `--regenerate` runs.

---

## F15. Partial answers repeat the refusal sentence
**Evidence:** TC18 answers the earned-leave part, then says "…do not provide any information about a leave
encashment policy. **I couldn't find this in the company documents.**" L4 answer relevancy = 0.00 (RAGAS reads it as
noncommittal). **Fix:** prompt rule 4 example: say what's missing in your own words; the exact refusal sentence is only
for full refusals. **Verify:** TC18 relevancy > 0.7, and L3 `is_refusal` still false for TC18.

---

## How to work on a finding
1. Make sure a baseline exists: `data/eval/runs/baseline.json`. If not, run
   `$env:EVAL_SET_BASELINE = "1"; python -m pytest evals`.
2. Make **one** change (e.g. add hybrid search).
3. Re-ingest if chunking or embeddings changed: `python -m scripts.ingest --reset`.
4. Run `python -m pytest evals` and read the **Run comparison** block:
   - the target cases should flip FAIL → PASS
   - **no** other case should flip PASS → FAIL
   - check the metric deltas (MRR, recall, threshold gap, refusal accuracy)
5. Re-run the manual cases that the change touches (test-strategy exit criteria).
6. If it's better overall, promote the run to baseline and update this doc: mark the finding **fixed**, with the
   commit and the before/after numbers.
