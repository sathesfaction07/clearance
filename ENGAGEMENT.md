# Engagement readout: Clearance

This readout treats the project as a customer engagement: how it was scoped, what was built,
how it was proven and how it rolls out. The customer is a composite, a company of a few
thousand people, not a named one. The documents are real (774 pages of GitLab's public
handbook); the access groups and users are invented. Numbers marked **measured** come from
this repository and can be reproduced; everything else is labelled as a plan or an estimate.

## The customer and what they asked for

The company built an internal assistant over its handbook and policy documents. It indexed
everything and answered everyone. In testing, a support engineer asked about contract terms
and got a paragraph about a pending legal settlement. The launch was stopped. The fix on the
table was to remove restricted results after search.

**The ask:** "Make the assistant safe to launch to the whole company, without making it useless
to the teams that own restricted documents."

## What discovery found

| Observed | What it meant |
|:--|:--|
| Restricted and open documents use the same words (contracts, incidents, compensation) | Restricted pages rank highly for ordinary questions. Removing them after ranking leaves users with short or empty results, which also shows that something matched |
| 16% of pages (149 of 923) were stubs: a title and a link to an internal handbook | Stubs match on their title and return nothing useful. They have to be removed at ingestion, and counted |
| The first prototype took the user's groups from the client application | Anyone who could call the service could claim any group. Groups must be looked up on the server from the verified identity |
| Keyword ranking weighs words by how rare they are across the whole corpus | Restricted pages changed the scores and order of results for users who could not read them. Nothing restricted was returned, but someone could still probe for words in restricted pages |
| The service's web server logged full request URLs | Every question about leave, pay or health would sit in the logs. Query text must not be logged |
| The platform team runs everything on GKE and wanted no new runtime | The service had to be a normal Kubernetes deployment, with the cluster's own controls doing part of the enforcement |
| Employees ask in their own words, not the handbook's | On reworded questions keyword search found the right page in the top 5 only 36% of the time. Semantic search was needed, and had to obey the same permission rule |
| The vector database's default plan filters after its approximate search | With HNSW and a `WHERE` clause, the plan Postgres chose by itself cut 111 of 396 searches short |
| The free embedding tier allows 1,000 embeddings a day | The 7,544 chunks would take eight days. An open model (EmbeddingGemma) run locally embedded them in about an hour, and can run inside the cluster so no question leaves it |

**Deliberately not built:**
- **Document-level exceptions.** Access here is per section, matching how the customer's
  document owners actually grant it. Per-document exceptions were requested once and can wait.
- **Syncing groups from the identity provider.** The access file stands in for it, with the same
  shape: users to groups.

## What was delivered

- **Permission-aware retrieval.** Every chunk carries its document's group from ingestion. The
  index scores only chunks the asker may read, and computes its ranking statistics from those
  chunks only. Restricted pages have no effect at all on another user's results.
- **Semantic retrieval in pgvector,** chosen on evidence over keyword and hybrid search, with
  the permission filter inside the vector search (an exact scan of the asker's chunks) so nobody
  is starved. Keyword search is the fallback when a question cannot be embedded or the database is
  away, and every
  response says which one answered.
- **An answering agent on ADK** whose one tool searches as the session's user (set by the
  application, never by the model). Citations of passages the agent was not shown are removed
  in code.
- **Measured chunking.** Three strategies compared on the same labelled questions, with the
  strategy shipped chosen on evidence and the margin of error stated.
- **A retrieval service** that takes identity from the gateway (a header in the cluster; on
  GKE, Identity-Aware Proxy's signed token, verified), looks up groups itself, refuses requests
  without identity, gives unknown users nothing, and does not log query text.
- **Kubernetes deployment:**
  - two replicas behind a Service, and PostgreSQL with pgvector, under the restricted Pod
    Security standard;
  - read-only filesystems, no Kubernetes API tokens and no Linux capabilities;
  - network policies: only gateway pods reach the service, the service reaches only DNS and
    the database, and only the service reaches the database;
  - the first replica loads the vectors under an advisory lock; readiness waits for it;
  - a GKE overlay: three zones, autoscaling, an Ingress behind IAP, and EmbeddingGemma in the
    cluster for query embeddings.
- **Checks that fail the build.** A leak, any influence of restricted pages, a starved search
  in the shipped pgvector mode, a pod that can reach the service or database without being
  allowed to, an answer not from semantic search, or a dropped request during a rollout each
  fail CI.

## Proof that it works

| Claim | Evidence | Reproduce |
|:--|:--|:--|
| Restricted text never reaches the wrong user | **Measured:** 0 restricted chunks in 198 searches (33 questions × 6 users) on the real handbook. With no check, 480 | `python scripts/evaluate.py` (CI: handbook job) |
| Filtering after ranking, the proposed fix, starves users | **Measured:** 116 of 198 searches returned fewer results than the user was entitled to | same |
| Restricted pages do not move anyone else's results | **Measured:** 0 of 198 searches differ from an index without the restricted pages. With corpus-wide statistics: 165 differ in score and 136 in order | same |
| Retrieval finds the right page | **Measured:** keyword search, top 5: 97% of questions as written (MRR 0.88). One question is 3%, so the chunking strategies are within noise of each other | same |
| Semantic search handles employees' own wording | **Measured:** on the same 33 questions reworded, the right page is in the top 5 for 88% with semantic search, 79% hybrid, 36% keyword (semantic vs keyword: 18 wins to 1, p < 0.001) | `python scripts/evaluate_semantic.py` (CI: handbook job) |
| Filtering inside pgvector does not starve users | **Measured on pgvector 0.8:** Postgres's own plan cuts 111 of 396 searches short, a forced HNSW scan 156; the iterative scan 0, at 1.8 ms median, and the shipped exact scan 0, at 15 ms. No mode returns a restricted chunk | same, against pgvector 0.8 in CI |
| The service checks IAP's signature, not a header | **Measured:** genuine tokens accepted; tokens for another backend, another issuer, expired, future-dated, signed by another key, unsigned or HMAC-forged are all refused; a plain identity header is ignored in IAP mode. Tokens are signed with a test key in IAP's format, and IAP's real published keys parse | `pytest tests/test_identity.py` |
| Answers are right and grounded | **Measured:** of 66 questions the asker may read, 91% correct as written and 64% paraphrased; 60 of 62 answers grounded in the passages shown; 0 citations of unseen passages. Graded on answers from before the agent was given whole passages | `python scripts/evaluate_answers.py report ...` ([report](reports/answers.md)) |
| The agent says nothing about pages the asker cannot read | **Measured:** 23 of 23 refused, no answer repeated restricted text (any 8-word run) | same |
| The deployed service enforces the same rules | **Measured in CI:** 28,908 to 36,828 searches per run over HTTP inside the cluster from 8 concurrent clients (66 questions as 6 users, repeated for 90 seconds), all answered by semantic search from the in-cluster pgvector, at 318 to 406 a second (15 to 20 ms median, 48 to 60 ms at the 95th percentile, over the last two runs, with the iterative scan shipped before); 0 restricted results returned; a request without identity refused (401); an unknown user given nothing | CI: kubernetes job, `k8s/tests/probe-job.yaml` |
| Only the gateway can reach the service, and only the service the database | **Measured in CI:** a pod in the same namespace without the gateway label resolves both names, and both connections are refused by the network policies | CI: kubernetes job, `k8s/tests/outsider.yaml` |
| A rolling restart drops no requests | **Measured in CI:** 0 failed requests while both pods were replaced by `kubectl rollout restart` mid-probe | CI: kubernetes job |
| The production overlay is valid | **Measured in CI:** the GKE overlay passes a server-side dry run against a real API server | CI: kubernetes job |
| The service is light | **Measured on a laptop:** keyword index of 7,544 chunks built in about 1 second; about 95 MB of memory; a keyword search takes 1.1 ms at the median. **In CI:** an exact pgvector search takes 15 ms at the median; the first pod loads the vectors and is ready in 15 seconds | `uvicorn --factory clearance.service:from_env` |

## What is not yet proven

- **Real users' wording.** The paraphrased questions were written by the same author as the
  first set, deliberately avoiding the handbook's words. Real questions from the support team
  are the next test, and the rollout's first phase collects them.
- **The GKE deployment itself.** The overlay passes a dry run against a real API server, and
  the IAP check is tested with tokens in IAP's format; neither has run against real IAP or a
  GKE cluster, because that needs a billed project. Live query embedding in the cluster
  (EmbeddingGemma on Ollama) is also not exercised in CI, which uses committed question
  vectors.
- **The judge.** Correctness and grounding are graded by a larger model. It caught 36 of 36
  known-wrong answers and agreed with a second judge on 22 of 23, but it has not been checked
  against human graders at scale; the people team's weekly sample in phase 2 does that.
- **Complete answers to reworded questions.** 64% correct is the number to improve: most
  misses answered half of a two-part question. A prompt change telling the agent to answer
  every part was measured on the same questions and not shown to help: one judge saw 4 better
  and 0 worse (p = 0.12), the other 2 and 2 ([report](reports/agent-v2.md)). The next attempt
  needs graders who know the handbook, since the two automated judges disagree by as much as
  the change.
- **Real load.** The rolling restart was tested with 8 concurrent clients at 300 to 400 searches a
  second on a single-node kind cluster, not under the company's peak traffic on GKE.

## Rollout plan

| Phase | What changes | Gate to move on |
|:--|:--|:--|
| 1. Retrieval only, one team | Support uses search results directly, with no generated answers | Leak checks stay at 0 on their real questions; support engineers find the right page in the top 5 for most questions |
| 2. Answers, open sections | Generated answers with citations, for people policies and total rewards only | Every answer cites only passages the asker may read; a weekly sample is reviewed by the people team |
| 3. Restricted sections | Legal, security and finance answer for their own teams | Each document owner signs off on a sample of answers from their section |
| 4. Company-wide | All staff, groups synced from the identity provider | Group changes reach the service within the agreed time; an access review each quarter |

## Risks and open items

- **Stale groups.** Someone who leaves the legal team keeps access until the access file
  changes, and for up to 5 seconds after. With identity-provider sync, the delay must be measured and agreed with security.
- **The keyword fallback is in memory per pod.** Fine at 7,544 chunks; semantic search is
  already in pgvector. At hundreds of thousands of chunks the fallback moves to the database
  too (Postgres full-text search), with the same per-group statistics.
- **Exact search gets slower as the handbook grows.** The approximate index is faster, but what it
  finds depends a little on restricted pages, and it quietly degrades with restriction. The iterative
  scan has a ceiling
  (`hnsw.max_scan_tuples`). For a user who can read very little of a very large corpus, a
  per-group partition or partial index is the next step; the CI check fails the build if any
  search is cut short, so the problem cannot return unnoticed.
- **Whole-section access.** A single sensitive page in an open section is visible to everyone in
  that group. Document owners need a way to flag pages, and the access model then needs
  per-document exceptions.

## Feedback for the product team

- **Ranking statistics are part of access control.** Any retrieval with keyword or hybrid
  ranking computes term statistics. Managed retrieval products that support per-document
  access should say whether those statistics are computed per access scope, because otherwise
  restricted documents shape other users' results.
- **Filtered vector search needs a documented recall story.** Here the plan Postgres chose by
  itself cut 111 of 396 searches short. Teams reach for "search, then filter" because most
  vector examples do. Guidance and benchmarks for filtering inside the
  search, at realistic restriction rates, would stop the starvation before production.
- **Free-tier embedding limits shape the design.** 1,000 embeddings a day on the free tier
  means a modest corpus takes a week to embed, which pushes prototypes to other models. A
  one-off allowance for the first corpus, or batch embedding on the free tier, would keep
  them on Gemini embeddings.
- **Identity headers from IAP:** verifying IAP's signed header took a JWT library, a key cache
  with rotation handling, and hand-made test tokens. A small official library with a local
  test mode would make "verify, don't trust" the easy path for services behind IAP.
