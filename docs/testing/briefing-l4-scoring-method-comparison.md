# AI assistant quality check: scoring method comparison

2026-12-20 · QA

## Summary

Scoring the AI assistant two different ways gave the same score for each question, but the averages came out very differently. On 25 test questions, our method and the standard RAGAS method agreed within 0.04 on every question both of them scored. The standard method's averages were 0.10 to 0.16 lower, because it also scores questions where a score means nothing, such as correct refusals.

We will keep our current method. This run does not call for any change to the product.

## What we tested

We scored one saved set of assistant answers twice, with the same AI judge (Qwen2.5-72B) both times.

- **Our method** applies each quality measure only where it makes sense. For example, a refusal is not checked against the documents.
- **The standard RAGAS method** applies every measure to every question.

The 25 questions cover HR, leave, product and marketing topics. They also include questions the assistant should decline: off-topic questions and one attempt to manipulate it.

## Results

Scores run from 0 to 1, and higher is better. The last column is the fair comparison: the standard method, averaged over the same questions our method scored.

| Quality measure | Our method | Standard method, all questions | Standard method, same questions |
| --- | --- | --- | --- |
| Answers are backed by company documents | 0.99 | 0.87 | 0.99 |
| Answers address the question asked | 0.81 | 0.65 | 0.81 |
| Answers contain the expected facts | 0.59 | 0.46 | 0.57 |
| Search finds the information needed | 0.89 | 0.79 | 0.88 |
| Search results are on topic | 0.87 | 0.74 | 0.91 |

Each average covers 16 to 18 questions for our method, 19 to 23 for the standard method on all questions, and 14 to 17 for the standard method on the same questions. The counts differ because the standard method lost some checks to failed calls.

## What the results mean

- **The measurements are reliable.** On the same questions, both methods agree within 0.04. The scores reflect the assistant, not the tool that measures it.
- **The standard method counts correct behaviour as failure.** It scored a correctly refused manipulation attempt 0, and did the same for questions with no matching documents. This alone drops "backed by documents" from 0.99 to 0.87, below our 0.90 pass mark.
- **The standard method hides failed checks.** 10 of 125 checks failed from timeouts or connection errors, and they showed up as blanks. Our method records every failed check and fails the run if more than 10% fail.
- **The standard method is slower.** It took over 10 minutes, compared with about 4 for ours.

## Recommendation and open quality risks

We keep our current method as the quality gate. Its figures show the assistant stays grounded in company documents (0.99) and usually finds the information it needs (0.89).

- **Main gap: complete answers.** On average, answers contain 59% of the expected facts. Part of this comes from how our reference answers are written. On this measure the AI judge agrees with manual review only 54% of the time, so treat the figure as directional.
- **Known issue: unnecessary refusals.** The assistant sometimes declines questions it could answer, 2 to 3 of 22 in recent runs.

With 25 test questions, these figures show direction, not exact rates.

## Next steps

1. Finish manual review of the remaining test questions, then re-check how often the AI judge agrees with it.
2. Rewrite each reference answer as one sentence per required fact, then re-score answer completeness.
3. Re-score the same answers 2 to 3 times to measure how consistent the AI judge is.
