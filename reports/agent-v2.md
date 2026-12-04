# Agent instruction, version 2 against version 1

The first evaluation found that most wrong answers to reworded questions answered only one
part of a two-part question, or used a country-specific page for a company-wide question.
Version 2 of the instruction (`INSTRUCTION_V2` in `src/clearance/agent.py`) adds three rules:
answer every part, match the question's scope, and allow up to six sentences.

Both versions answered the same 99 questions as the same users, with the same model and
retrieval. Each question is compared with itself (paired), and the p-value is a two-sided
sign test on the questions whose result changed.

## Main judge: Gemma 4 31B

| Questions | Version 1 | Version 2 | Better | Worse | Sign test p |
|:--|--:|--:|--:|--:|--:|
| As written | 30/33 | 29/33 | 1 | 2 | 1.00 |
| Paraphrased | 21/33 | 25/33 | 4 | 0 | 0.12 |
| About unreadable pages (refused) | 23/23 | 22/23 | 0 | 1 | 1.00 |
| Not in the handbook (refused) | 9/10 | 9/10 | 0 | 0 | 1.00 |

## Second judge: gemini-3.5-flash-lite

| Questions | Version 1 | Version 2 | Better | Worse | Sign test p |
|:--|--:|--:|--:|--:|--:|
| As written | 33/33 | 31/33 | 0 | 2 | 0.50 |
| Paraphrased | 27/33 | 27/33 | 2 | 2 | 1.00 |

This judge is more lenient than Gemma: it passed 60 of 62 version 1 answers, where Gemma
passed 51. It did reject all 36 answers known to be wrong (answers to a different question,
and real answers with their numbers changed), so it is lenient, not blind.

## Other checks on version 2

- Grounded in the passages shown: 61 of 63 graded answers. Citations of passages the agent
  was never shown: 0.
- The one question about an unreadable page that version 2 did not refuse asked about a
  support program for people who want to become managers. Version 2 answered from pages the
  user may read (the growth and development fund and other career resources), and said the
  handbook did not describe such a program. It repeated no restricted text. Retrieval never
  returns restricted passages, so this is a change in when the agent says "not found", not a
  leak.

## Decision

Version 2 was not shown to be better. The one judge that saw a gain on reworded questions saw
it on 4 questions (p = 0.12); the other saw none, and both scored version 2 slightly lower on
questions as written. Version 1 stays the default, and the published answer figures are
version 1's. Version 2 is kept and can be run with `--agent v2`.

The next attempt at complete answers should be checked by people who know the handbook,
because on these 33 questions two automated judges disagree by as much as the change itself.

Reproduce:

```
python scripts/evaluate_answers.py run --agent v2 --out runs/answers-v2.jsonl
python scripts/evaluate_answers.py judge --answers runs/answers-v2.jsonl --out runs/judged-v2.jsonl --no-controls
python scripts/evaluate_answers.py compare runs/answers.jsonl runs/judged.jsonl runs/answers-v2.jsonl runs/judged-v2.jsonl
```
