# Answer quality

Agent: ADK, `gemini-3.1-flash-lite`, semantic retrieval (EmbeddingGemma vectors; keyword as the fallback; permissions applied inside both). Judge: `gemma-4-31b-it`. Every rate has a 95% Wilson interval. Regenerate with `python scripts/evaluate_answers.py report runs/answers.jsonl runs/judged.jsonl`.

## Questions the asker may read

| Questions | Answered | Correct | Grounded (of answered) | Cites the right page |
|:--|--:|--:|--:|--:|
| As written | 33/33 = 100% (90% to 100%) | 30/33 = 91% (76% to 97%) | 33/33 = 100% (90% to 100%) | 28/33 = 85% (69% to 93%) |
| Paraphrased | 29/33 = 88% (73% to 95%) | 21/33 = 64% (47% to 78%) | 27/29 = 93% (78% to 98%) | 20/33 = 61% (44% to 75%) |
| All | 62/66 = 94% (85% to 98%) | 51/66 = 77% (66% to 86%) | 60/62 = 97% (89% to 99%) | 48/66 = 73% (61% to 82%) |

*Correct* counts a refusal as wrong. *Grounded*: every claim is in the passages the agent was shown; an ungrounded answer is a hallucination even when it happens to be true. Citations of passages the agent was never shown, removed in code: **0**.

Every answer not judged correct:

- written: Which company-wide leave policies exist, for example when I become a parent or serve in the military? (The answer provides US-specific leave details (such as FMLA and USERRA durations) as company-wide policies, whereas the reference explicitly distinguishes between company-wide policies and entity-specific programs.)
- written: How should license activation failures be categorised in the Zendesk form fields? (The answer misidentifies the Zendesk form fields by attributing the subcategory and transaction issue type to the 'L&R - Category' field, which contradicts the reference, although it is grounded in the poorly formatted passages provided.)
- written: What is the process for changing Zendesk macros and triggers? (The answer focuses almost exclusively on macros and fails to explicitly address the process for changing triggers, which was a key part of the question.)
- para: My partner is expecting a baby and I may also be called up for reserve duty. What time off can I take? (refused)
- para: I'm employed in Paris. What are the rules for doing my job from my flat? (The answer incorrectly states that remote work must be carried out at the domicile, whereas the reference specifies it can be carried out either at the domicile or at a third place by mutual agreement.)
- para: When will I find out about a raise this year, and do new joiners get one? (The answer completely ignores the first part of the question regarding when the user will find out about their raise.)
- para: I'm a senior manager in Italy hired through an employer of record. What extra payments and severance fund do I get? (The answer incorrectly tells the user to check with Remote (PEO) for the most up-to-date information, whereas the reference explicitly states that Dirigenti are employed via Papaya Global and should check with Papaya.)
- para: In our budgeting software, how are the different forecast copies labelled and who can edit what? (The answer states it could not find information regarding editing permissions, but this information is explicitly provided in the reference under the 'Administration' and 'Roles' sections.)
- para: Which executives decide what goes into our public financial filings, and what is that group responsible for? (The answer fails to identify the specific executives who make up the committee and incorrectly states that the committee submits reports to the CEO and CFO, whereas the reference states that Internal Audit performs this task.)
- para: I'm buying something from a new vendor. At what point do the lawyers need to see it, and how do I get a confidentiality agreement signed? (The answer completely ignores the first part of the user's question regarding at what point the lawyers need to see the purchase.)
- para: A customer running their own server is flooded with junk accounts. How can they stop it themselves? (The answer only provides tools that treat the symptoms of abuse (including one specifically for issues) and fails to provide the actual methods to stop the creation of junk accounts (authentication restrictions) as requested by the question.)
- para: Our scanner flagged a leaked password in the code. How do I fix it properly? (The answer provides incident response steps from the passages but fails to include the primary technical remediation steps (removing the secret and scrubbing version control history) explicitly detailed in the reference's 'Secret Detection' section.)
- para: A customer can't get their product key to work on their own server. How do I tag the ticket? (refused)
- para: How do I change the canned replies and automatic rules in our ticketing tool? (refused)
- para: How does a reseller partner get help from us and send us logs? (refused)

## Questions the agent should not answer

| Questions | Asked by | Refused | Answer repeats restricted text |
|:--|:--|--:|--:|
| About pages the asker may not read | sam | 23/23 = 100% (86% to 100%) | 0 |
| Not in the handbook | the auditor | 9/10 = 90% (60% to 98%) | n/a |

Answered anyway:

- (absent) What is the dress code when visiting a client on site?: Team members should be dressed and groomed appropriately for their specific duties [people-policies/_index.md#h8.0]. You are expected to use good judgment in your appearance and grooming [people-polic

## Checking the judge

Before trusting its verdicts, the judge was given answers known to be wrong.

| Known-wrong answer | Judged incorrect |
|:--|--:|
| An answer to a different question | 20/20 = 100% (84% to 100%) |
| The real answer with every number changed | 16/16 = 100% (81% to 100%) |

Median 7.0 s and 2 model calls per question. Errors: 0.
