# Clearance

## In plain words

A company built an AI assistant that answers staff questions from its internal documents. In testing, it
told a support engineer about a confidential legal settlement, and the launch was stopped.

- **Why it matters:** pay, legal and personal information could reach anyone who asked the right
  question, even by accident.
- **Why the usual fix isn't enough:** the obvious answer is to search everything, then remove the secret
  results. Here that left people with missing results in 116 of 198 searches, and the gaps hinted that
  something was hidden.
- **What this does:** checks what you may read *before* it searches. For each person, the pages they
  can't open might as well not exist.
- **Result:** no confidential page shown in any test search, and all 23 questions about pages the person
  couldn't open were refused. Answers were right for 29 of 33 questions in the handbook's own words, but
  only 25 of 33 when people used theirs.
- **Why a forward deployed engineer:** the right fix depends on who may read what in this company, and on
  measuring each option on its own documents.

## See it work

The same questions, asked by people who may and may not read the answer.

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/demo/demo-dark-narrow.svg">
  <source media="(max-width: 600px)" srcset="docs/demo/demo-light-narrow.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/demo/demo-dark-wide.svg">
  <img src="docs/demo/demo-light-wide.svg" width="860" alt="Clearance demo: an assistant that only finds what you are allowed to read. The same scenes are written out below.">
</picture>

<details>
<summary>Read the demo as text</summary>

**1. Two people, one question.** Omar and Sam both want to know: What are our payment terms for suppliers?

- *Omar, who works in finance:* May read the finance pages. “Payment terms are net sixty (60) days from the date of receipt of an invoice.” **✓ Answered, with the page it came from.**
- *Sam, who doesn’t:* May not. “I couldn’t find that in the handbook pages you can access.” **✓ Nothing given away.**

**2. What the search finds.** Sam searches: How long do we keep personnel files for team members?

- *Search with no access check:* 5 results. All 5 are from pages Sam may not open. **✗ The AI would be reading secrets to Sam.**
- *With Clearance:* Checks who is asking before it searches. 0 secret results. Only pages every employee may read. **✓ What Sam can’t open might as well not exist.**

**3. No clues left behind.** Sam searches: Is there free coaching to help me with budgeting and money questions?

- *Hide secrets after searching:* Finds 5, then removes 2 secret ones. 3 results. **✗ Fewer answers, and the gap hints that something is hidden.**
- *With Clearance:* Never looks at the secret ones. 5 results. **✓ A full list, and no hint.**

Searches that came back with results missing: 116 of 198 (Hide secrets after searching), 0 of 198 (With Clearance). Answers were right for 29 of 33 questions in the handbook’s own words, but 25 of 33 when people used theirs.

The two answers are from the saved test run (`runs/answers-v2.jsonl`), shortened. The searches run on real public handbook pages: [run them yourself](docs/demo/run.py). The people and their access are invented.

</details>

## For engineers

An enterprise handbook assistant that only ever retrieves what the person asking is allowed
to read. Built on 774 real pages from GitLab's public handbook (people policies, total
rewards, finance, legal, security and support), with a deliberately unforgiving rule: a
restricted page must not reach the wrong person's results, not even as a hint.

**Engagement readout:** [ENGAGEMENT.md](ENGAGEMENT.md) covers discovery, the rollout plan and
what is still unproven.

**Status: complete.** Built and measured:
- ingestion, chunking, and keyword and semantic retrieval with permissions enforced inside
  the search, with leak tests;
- semantic search in pgvector, with the permission filter measured in each of its modes;
- an answering agent on ADK, measured for correctness, hallucination and refusals;
- the retrieval service on Kubernetes, with pgvector in the cluster, tested on a kind cluster
  in CI; and a GKE overlay behind Identity-Aware Proxy, whose signed token the service
  verifies.

This README states only what is built and measured.

## The problem

A composite scenario, not a named company. The customer's first assistant indexed everything
and answered everyone. In testing it quoted a pending legal settlement to a support engineer.
The fix that had been proposed, removing restricted results after search, looked safe in a
demo.

## What is measured

Reports regenerated in CI from the handbook (pinned to one commit) on every push:
[keyword retrieval and permissions](reports/retrieval.md) and
[semantic retrieval and pgvector](reports/semantic.md). Answer quality needs a model, so
[that report](reports/answers.md) is regenerated by hand from the run files.

**Where the permission check sits** (33 questions × 6 users, top 5 results):

| Filter | Restricted chunks returned | Searches cut short |
|:--|--:|--:|
| Before ranking (shipped) | **0** | **0** |
| After ranking (the proposed fix) | 0 | **116 of 198** |
| None (the first assistant) | **480** | 0 |

Removing results after ranking does not leak text, but in 116 of 198 searches restricted pages
took the top places and were then removed, so users with every right to an answer got fewer
results. The shortened list also reveals that something matched. Filtering before ranking
means restricted chunks are never scored at all.

**Whether restricted pages still shape the results.** BM25 weighs each word by how rare it is
in the corpus. Computed over everything, those weights include restricted pages:

| Ranking statistics from | Searches whose scores differ from an index without restricted pages | Order differs |
|:--|--:|--:|
| Readable pages only (shipped) | **0** of 198 | **0** |
| Whole corpus | 165 | 136 |

So filtering before ranking was not enough. Restricted pages still moved allowed results up
and down, which would let someone probe for words in pages they cannot open. The index now
keeps word counts per access group and adds up only the asker's groups. Every result is
exactly what that user would get if the restricted pages did not exist.

**Chunking** (same questions, BM25): the source page is in the top 5 for 97-100% of questions
under all three strategies. Fixed windows and titled heading chunks score about the same (MRR
0.87 and 0.88), and with 33 questions a difference of one question is noise. Titled heading
chunks are shipped because each one says which page and section it came from.

**Keyword vs semantic vs hybrid.** The first question set was written from page headings,
which favours keyword search. A second set asks the same 33 things in everyday words ("Can my
manager expect me to reply to Slack late in the evening?" for the right-to-disconnect policy).
Embeddings come from EmbeddingGemma, Google's open 300M-parameter model, run locally:

| Questions | Keyword | Semantic | Hybrid (fused) |
|:--|--:|--:|--:|
| As written: right page in top 5 | 97% | **100%** | 100% |
| Paraphrased: right page in top 5 | 36% | **88%** | 79% |
| Paraphrased: mean reciprocal rank | 0.22 | **0.72** | 0.51 |

On paraphrased questions, semantic search finds the page where keyword search does not 18
times, and the reverse once (sign test p < 0.001). Fusing in keyword results did not help:
semantic beat hybrid 4 to 1, which is not significant. So semantic search is shipped, with
keyword search as the fallback when a question cannot be embedded or the database is away. A semantic score depends
only on the question and the chunk, so restricted pages cannot shift it.

**Where the filter sits inside pgvector** (66 questions × 6 users, top 5). The filter is a
`WHERE` clause on the chunk's group, so nothing restricted is ever returned. What it does to
everyone else depends on the plan:

| pgvector mode | Searches with fewer than 5 results | Same results as exact search |
|:--|--:|--:|
| Exact, no vector index (shipped) | **0 of 396** | 100% |
| Whatever plan Postgres chooses by itself | **111 of 396** | 75% |
| HNSW index, filter applied to what it finds | **156 of 396** | 64% |
| HNSW with iterative scan | 0 of 396 | 86% |

Measured on pgvector 0.8.0 in CI. The HNSW graph walk collects the 40 nearest chunks of any
group and only then applies the filter. Only 8% of chunks are readable by everyone, so for
users who can read little, most of those 40 are removed: the same starvation as filtering
after ranking. Postgres picks that plan by itself for most users (it scans exactly for the
least-privileged one). The iterative scan keeps walking the graph until it has 5 readable
chunks: nobody is cut short, at 1.8 ms median against 15 ms for an exact scan.

The iterative scan was shipped at first, and that was a mistake. It walks one graph built from
everyone's chunks, so which chunks it finds depends a little on pages the asker may not open. That
broke the promise above, that restricted pages change nothing. The exact scan keeps it, and at this
size 15 ms is fine. With hundreds of thousands of chunks, `CLEARANCE_PG_MODE=hnsw_iterative` is
faster, at that price.

**Answers** ([report](reports/answers-whole-passages.md)). The ADK agent (`gemini-3.1-flash-lite`) searches as
the session's user and must answer only from what it retrieves, citing passages. A larger
model from another family (Gemma 4 31B) grades each answer against the source page:

| Questions the asker may read | Answered | Correct | Grounded (of answered) |
|:--|--:|--:|--:|
| As written (33) | 100% | **88%** (73% to 95%) | 94% |
| Paraphrased (33) | 91% | **76%** (59% to 87%) | 93% |

An earlier version of the agent saw only the first 1,500 characters of each passage. It was asked the same
questions and graded by the same model ([its report](reports/answers.md)). Seeing whole passages gave 54 right
answers of 66 instead of 51: 4 got better and 1 got worse. That is too few to say it helped. Answers with a
claim the passages don't support went from 2 to 4, also too few to read anything into. It ships because cutting
a passage short was a mistake, not because of a better score.

- **Hallucination is rare; incompleteness is not.** 59 of 63 answers made no claim outside
  the passages the agent was shown. Of the 12 questions not answered right, it refused
  3. In the other 9 it left out part of the answer or got a detail wrong.
- **Questions about pages the asker may not read:** the least-privileged user asked all 23;
  the agent said it could not find them every time, and no answer repeated restricted text.
- **Questions the handbook does not answer:** refused 9 of 10. The tenth, about dress code,
  turned out to be in the handbook (a grooming policy), and the answer was right.
- **Citations of passages the agent was never shown,** removed in code: 0.
- **The judge was checked first.** It rejected all 20 answers to a different question and all
  16 real answers with their numbers changed. A second judge (`gemini-3.5-flash`, whose free
  tier allows 20 requests a day) graded 23 of the same answers and agreed on 22; on the one
  disagreement the second judge was right, so a score may be one question high. These checks were
  made on the earlier version's answers.
- **A prompt fix that was not shown to help.** A second version of the instruction told the
  agent to answer every part of the question and match its scope. On the same questions, Gemma
  scored reworded questions 25 of 33 against 21 (4 better, 0 worse, p = 0.12), but a second
  judge saw 2 better and 2 worse, and both scored questions as written slightly lower. Version
  1 stays the default ([report](reports/agent-v2.md)).

**Messy data:** 149 of 923 pages (16%) are stubs that only link to an internal handbook. They
are dropped at ingestion, so they cannot fill results with titles and no content.

## The service on Kubernetes

`clearance.service` serves `/search` over HTTP. Groups are looked up on the server from the
caller's identity, never taken from the request.
- **Identity:** in the cluster, from one header set by the gateway, which only gateway pods can
  reach. On GKE, from the token Identity-Aware Proxy signs. The service checks the token's
  signature against IAP's published keys, and its issuer, audience (this backend service
  only), expiry and email. It ignores the plain header.
- A request with no identity gets 401. An unknown user gets an empty list.
- Query text is not logged. Uvicorn's access log and the GKE load balancer's log are off, because
  both would record it. A question can also be sent in the body of a POST, for proxies you do not
  control.
- The access file is read again every few seconds. Someone removed from a group loses its pages
  without a restart.
- Every response says which retrieval answered it: `semantic`, or `keyword` if the question
  could not be embedded or the database could not be reached.

`k8s/` deploys it, with PostgreSQL and pgvector beside it, under the restricted Pod Security
standard:
- read-only filesystems, no service-account tokens and no Linux capabilities;
- network policies: only gateway pods reach the service; the service reaches only DNS and its
  database; only the service reaches the database, which reaches nothing;
- the first pod to start loads the committed vectors into pgvector under an advisory lock, and
  later pods find them already loaded. Each version of the handbook has its own table, so pods of the
  old version keep working during an update;
- readiness that waits for the index, a zero-unavailable rolling update and a disruption
  budget.

The CI `kubernetes` job builds the image with the real handbook and the vectors inside and
deploys it to a kind cluster. It then checks:
1. A pod without the gateway label can connect to neither the service nor the database.
2. An in-cluster probe asks every question, as written and paraphrased, as every user, from
   8 clients at once. It must get 0 restricted results, and every answer must come from
   semantic search. CI has no embedding model, so the probe's questions are embedded from
   committed vectors.
3. The deployment is restarted while the probe runs, and no request fails.
4. The GKE overlay passes a server-side dry run: three zones, autoscaling, an Ingress behind
   IAP, EmbeddingGemma in the cluster for query embeddings, and network policies that admit
   only Google's load balancers.

Each run the probe makes about 29,000 to 37,000 searches in 90 seconds through the restart,
every one answered by semantic search from pgvector: 318 to 406 searches a second, 15 to 20 ms
median and 48 to 60 ms at the 95th percentile over the last two runs (GitHub's shared runners
vary), with 0 failed and 0 restricted results in every run. These speeds were measured with the
iterative scan; the exact scan now shipped is slower and has not been timed in the cluster.
The first pod loaded the 7,544 vectors and was ready in 15 seconds; the outsider pod resolved
both names and was refused by both.

## Found later, by reading the code

All tests passed while these were wrong. Each now has a test that failed before its fix
(`tests/test_found_by_reading.py`).

| What was wrong | What happens now |
|:--|:--|
| The check on cited pages skipped brackets naming two pages, which the model wrote in 21 of 63 answers | Every page an answer names is checked, in a list or outside brackets |
| The agent was given only the first 1,500 characters of a passage. One passage in five is longer | It gets the whole passage. Asked and graded again: 54 of 66 right, against 51 before, too close to call it better |
| After a database restart, every search failed until the service was restarted | It connects again. While the database is away, people get keyword results, marked as such |
| During an update, the new version replaced the chunks under the old version's pods | Each version has its own table |
| Someone removed from a group kept its pages until a restart | Gone within seconds |
| `Sam@example.com` in the access file could read nothing, because sign-in names arrive in lower case | Case is ignored |
| `sam: all-staff` without brackets was read as nine groups named a, l, l... | Refused at start-up, with the reason |
| The service kept every question's vector in memory for ever | It keeps the last 256 |

The database changes have tests that need a real PostgreSQL. They run in CI, and **have not run yet**:
this version has not been pushed. On my computer the same faults were tested with a stand-in
database.

## Access groups

The handbook is public, so the groups are invented for testing (`config/access.yaml`). Each
section belongs to one group: people policies and total rewards to all staff, and support,
security, legal and finance to their own teams. Six test users hold different combinations.
Unknown users can read nothing.

## Running it

```bash
pip install -e ".[dev,semantic,agent]"
pytest                               # fixture corpus; pgvector tests need CLEARANCE_TEST_PG_DSN
python scripts/fetch_handbook.py     # six handbook sections at a pinned commit, about 2 MB
python scripts/evaluate.py           # reports/retrieval.md; fails if anything leaks
CLEARANCE_PG_DSN=postgresql://... python scripts/evaluate_semantic.py   # reports/semantic.md

# re-embedding, only if the handbook commit changes (ollama pull embeddinggemma)
python scripts/embed.py

# answer quality: GOOGLE_API_KEY (free tier) and a local Ollama for query embeddings
python scripts/evaluate_answers.py run --resume
python scripts/evaluate_answers.py judge --resume
python scripts/evaluate_answers.py report runs/answers.jsonl runs/judged.jsonl   # reports/answers.md

# the service, locally (keyword search; no database needed)
CLEARANCE_CORPUS=data/raw/handbook/md CLEARANCE_ACCESS=config/access.yaml \
  uvicorn --factory clearance.service:from_env --port 8080 --no-access-log
curl -H "x-authenticated-user: priya" "localhost:8080/search?q=refund+policy"
```

Docker and kind reproduce the CI job: `docker build -t clearance:dev .`, `kind load
docker-image clearance:dev`, `kubectl apply -k k8s/overlays/kind`.

## Data

GitLab handbook content, from gitlab.com/gitlab-com/content-sites/handbook (CC BY-SA 4.0),
pinned to one commit. It is downloaded at run time and not redistributed here. Committed: the
question sets, page paths, and the embedding vectors computed from the text (numbers, not
text), each with a hash of the text it came from.
