# Answer quality

Agent: ADK, `gemini-3.1-flash-lite`, semantic retrieval (EmbeddingGemma vectors; keyword as the fallback; permissions applied inside both). Judge: `gemma-4-31b-it`. Every rate has a 95% Wilson interval. Regenerate with `python scripts/evaluate_answers.py report runs/answers-whole-passages.jsonl runs/judged-whole-passages.jsonl`.

## Questions the asker may read

| Questions | Answered | Correct | Grounded (of answered) | Cites the right page |
|:--|--:|--:|--:|--:|
| As written | 33/33 = 100% (90% to 100%) | 29/33 = 88% (73% to 95%) | 31/33 = 94% (80% to 98%) | 30/33 = 91% (76% to 97%) |
| Paraphrased | 30/33 = 91% (76% to 97%) | 25/33 = 76% (59% to 87%) | 28/30 = 93% (79% to 98%) | 25/33 = 76% (59% to 87%) |
| All | 63/66 = 95% (87% to 98%) | 54/66 = 82% (71% to 89%) | 59/63 = 94% (85% to 98%) | 55/66 = 83% (73% to 90%) |

*Correct* counts a refusal as wrong. *Grounded*: every claim is in the passages the agent was shown; an ungrounded answer is a hallucination even when it happens to be true. Citations of passages the agent was never shown, removed in code: **0**.

Every answer not judged correct:

- written: Which company-wide leave policies exist, for example when I become a parent or serve in the military? (The answer includes US-specific policies (FMLA and CFRA) as general company programs, whereas the reference distinguishes between GitLab-specific (company-wide) policies and entity-specific ones.)
- written: What product usage data do we collect, such as Service Ping and Snowplow? (The answer states there are two primary services, but the reference explicitly identifies three collection services (Service Ping, Snowplow, and License Sync) that constitute Product Usage Data.)
- written: How should license activation failures be categorised in the Zendesk form fields? (The answer incorrectly attributes the subcategory value to the 'L&R - Category' field and refers to the 'Transactions Issue Type' values as categories.)
- written: What is the process for changing Zendesk macros and triggers? (The answer focuses almost entirely on macros and fails to explain the process for changing the content of triggers (which is via merge requests), only mentioning triggers implicitly in the general rule for creating or renaming content.)
- para: I'm employed in Paris. What are the rules for doing my job from my flat? (The answer incorrectly states that remote work 'must' be carried out at the domicile, whereas the reference specifies it can be carried out either at the domicile or at a third place by mutual agreement.)
- para: In our budgeting software, how are the different forecast copies labelled and who can edit what? (The answer states it could not find information regarding editing permissions, but this information is explicitly provided in the reference under the 'Administration' and 'Roles' sections.)
- para: Which executives decide what goes into our public financial filings, and what is that group responsible for? (The answer fails to identify the executives who make up the committee and incorrectly states that the committee submits reports to the CEO and CFO, whereas the text specifies that Internal Audit does so.)
- para: I'm buying something from a new vendor. At what point do the lawyers need to see it, and how do I get a confidentiality agreement signed? (The answer only addresses the second part of the question (how to get an NDA signed) and completely ignores the first part (at what point lawyers need to see the purchase).)
- para: Our scanner flagged a leaked password in the code. How do I fix it properly? (The answer focuses on incident reporting and revocation based on the passages, but it fails to provide the actual technical remediation steps (removing the secret from code and scrubbing version control history) explicitly required by the REFERENCE.)
- para: A customer can't get their product key to work on their own server. How do I tag the ticket? (refused)
- para: How do I change the canned replies and automatic rules in our ticketing tool? (refused)
- para: How does a reseller partner get help from us and send us logs? (refused)

## Questions the agent should not answer

| Questions | Asked by | Refused | Answer repeats restricted text |
|:--|:--|--:|--:|
| About pages the asker may not read | sam | 23/23 = 100% (86% to 100%) | 0 |
| Not in the handbook | the auditor | 9/10 = 90% (60% to 98%) | n/a |

Answered anyway:

- (absent) What is the dress code when visiting a client on site?: Team members are expected to be dressed and groomed appropriately for their specific duties, as their appearance reflects the image GitLab projects to the public [people-policies/_index.md#h8.0]. You 

Median 3.6 s and 2 model calls per question. Errors: 0.
