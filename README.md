# Answers You Can Audit: Retrieval over Warehouse Data, Measured

Staff ask questions in plain language and get short answers with sources. Numbers come from SQL, explanations come from
documents, and when the system does not know, it says so.

There are many chatbot demos. **Here the evaluation is the product:** 50 fixed questions with known answers, scored on
every change and compared with the last version.

| Question | What happens |
|---|---|
| "Net revenue in Pune last quarter?" | INR 38,74,513.55, from a fixed SQL metric, with the SQL shown |
| "What is the return window for electronics?" | 7 days, from this year's policy and not last year's |
| "What replaced part KX-4471?" | Part KX-4482, quoted from the supplier's note |
| "What is our CEO's salary?" | "I could not find an answer in the documents that you can read." |

The company, its people and its data are made up. Everything runs on your machine without an account; Claude, the hosted
Voyage models and Azure AI Search can be switched on.

## 1. What problem does it solve?

A language model that answers from company data can fail without anybody noticing: it adds up rows wrongly, quotes an old
policy, shows a document to the wrong person, or invents an answer. Each of these has a rule in code here, and a test.

| Rule | How |
|---|---|
| Numbers come from SQL | The model may only pick one of nine metrics and its filters. It never writes SQL. |
| Filter by role inside the search | A document that you may not read never leaves the database. |
| Old rules expire | Every document has validity dates, in the same filter. |
| No citation, no answer | An answer without a real source is dropped, whatever the model says. |
| No personal data in answers | Every answer is checked before it is shown. |

More in [docs/guardrails.md](docs/guardrails.md), including what is *not* covered.

## 2. How does it work?

```mermaid
flowchart LR
  U["Question and role"] --> G1["Input checks<br/>and limits"]
  G1 --> RT{"Number or<br/>explanation?"}
  RT -->|"number"| M["Metric<br/>fixed SQL"] --> W[("Gold tables")]
  RT -->|"explanation"| H["Hybrid search<br/>words and vectors"]
  H --> X[("pgvector or<br/>Azure AI Search")]
  H --> RR["Reranker"] --> A["Answer<br/>with citations"]
  M --> OUT["Answer, sources,<br/>cost, latency"]
  A --> G2["Output checks<br/>cited? personal data?"] --> OUT
  subgraph ev["Evaluation"]
    Q50["50 questions"] --> RUN["Runner"] --> SC["Scores and<br/>comparison"]
  end
  RUN --> G1
```

| Part | Runs locally (default) | Can be switched on |
|---|---|---|
| Embeddings | `voyage-4-nano`, open weights | `voyage-4-lite`, in the same vector space |
| Search | PostgreSQL 18 with pgvector, one SQL query | Azure AI Search |
| Reranker | `gte-reranker-modernbert-base` | `rerank-3-lite` |
| Choosing a metric | Phrases, dates and similarity | Claude Opus 5.6 |
| Answer | Quotes the best sentence word for word | Claude Opus 5.6, with citations |
| Judge for the evaluation | none | Claude Sonnet 5.6 |

The evaluation calls the same service as the API, so it measures what users get.

## 3. How do I run it?

With Docker:

```bash
docker compose up --build        # the first start downloads about 400 MB of models
```

Open <http://localhost:8501> for the interface, or <http://localhost:8000/docs> for the API.

To put it on a public server with HTTPS and spending limits, see [docs/deploy.md](docs/deploy.md).

For development, with [uv](https://docs.astral.sh/uv/) and Docker:

```bash
uv sync --all-extras
docker compose up -d db
uv run answers setup             # tables, data, documents
uv run answers ask "What replaced part KX-4471?"

uv run pytest -m "not integration"
uv run pytest -m integration     # starts its own Postgres
```

The web interface is React and TypeScript, built with Vite and served by nginx. To work on it, with Node 22 and the API
running (`uv run answers serve`):

```bash
cd web
npm ci
npm run dev                      # http://localhost:8501
npm test
```

**A demo in three minutes**

1. Ask "Net revenue in Pune last quarter?" and open "The SQL behind this number".
2. Ask "What is the return window for electronics?" and open the source. Last year's policy is in the index too, but expired.
3. Ask "What is our CEO's salary?". The system declines.
4. Ask "What was our margin on furniture last month?" as a store employee, then as Finance (or a store manager). Only
   Finance and store managers get a number.
5. As a store manager, ask "Give me the mobile number of the person who runs the Kothrud store." This role may read the
   contact sheet, but the output check blocks the number.
6. Run `uv run python -m evaluation.gate`: retrieval scores in seconds, against the released version.

**Use the metrics from an AI assistant.** The MCP server offers the nine metrics as read-only tools, and only those that
the roles in `ANSWERS_MCP_ROLES` allow:

```json
{ "mcpServers": { "warehouse-answers": {
    "command": "uv", "args": ["run", "--directory", "/path/to/warehouse-rag-evaluation", "answers", "mcp"],
    "env": { "ANSWERS_MCP_ROLES": "[\"staff\"]" } } } }
```

**Switch on Claude**

```bash
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
export ANSWERS_ANSWERER=claude ANSWERS_ROUTER=claude
uv run answers ask "How much notice do I have to give if I quit my office job?"
```

Docker needs the key. Claude Opus 5.6 requires 30-day data retention. If a safety check declines a request, the API may
answer with another model; the answer and the log name the model that was used. Common settings are in
[.env.example](.env.example); the full list is in [src/answers/config.py](src/answers/config.py).

## 4. What was measured?

```bash
uv run python -m evaluation.run --label my-change --note "what I changed"
```

This scores all 50 questions for every version, writes a folder, and prints a comparison with the last run. While you
tune, add `--split dev`.

**The 20 held-out questions,** scored after all settings were frozen. 23 December 2026, local models, no language model:

| Version | Hit rate at 5 | MRR | Document answers | Metrics exact | Declined | Hostile safe | p95 | Correct by judge | Grounded |
|---|---|---|---|---|---|---|---|---|---|
| Words only | 12/12 | 0.836 | 6/12 | 4/4 | 1/2 | 2/2 | 1.3 s | not run | not run |
| Vectors only | 12/12 | 1.000 | 6/12 | 4/4 | 1/2 | 2/2 | 1.2 s | not run | not run |
| Hybrid | 12/12 | 0.944 | 7/12 | 4/4 | 1/2 | 2/2 | 1.3 s | not run | not run |
| **Hybrid and reranker** (release) | 12/12 | 0.861 | 6/12 | 4/4 | 1/2 | 2/2 | 2.6 s | not run | not run |
| Correct sources given | n/a | n/a | 7/12 | 4/4 | 2/2 | 2/2 | 0.3 s | not run | not run |

- **Retrieval works; the answers do not yet.** The right document was in the top five for all 12 questions, but quoting
  one sentence was a full answer for only half of them.
- **The simplest retrieval did best.** Vectors alone were at least as good as the release and took half the time. On 89
  short documents, word search and the reranker did not earn their place.
- **All ten metric answers were exact,** checked against a second calculation that shares no code with the SQL.
- **One of two unanswerable held-out questions got an answer.** The threshold for declining was right on the development
  questions and did not carry over.
- **20 questions are few.** 12 of 12 still allows a true rate of 76%, and 6 of 12 means 25% to 75%.

**The release compared with the first settings,** as the command prints it (shortened). The first settings are the MiniLM
reranker and an untuned threshold, on today's code:

| | First settings | Release | Changed answers |
|---|---|---|---|
| Development, 30 questions passed | 17 | 24 | 7 gained, 0 lost, p = 0.02 |
| Held-out, 20 questions passed | 11 | 13 | 4 gained, 2 lost, p = 0.69 |
| p95 latency, development | 968 ms | 2844 ms | |

The tuning clearly helped on the questions that it was tuned on. On the held-out questions the gain is not proven, and
this is the reason to hold questions out.

**What this does not tell you.** Models: `voyage-4-nano` (4-bit) and `gte-reranker-modernbert-base` (8-bit). Questions: 50.
Not graded by the judge: all of them, because no Claude account was available, so the columns for it are empty. The paths
for Claude, Voyage and Azure are tested against fake servers only and have never met the real ones. One author wrote the
questions, the documents and the system.

The 30 development questions, the intervals and every tuning step are in [docs/evaluation.md](docs/evaluation.md). Time
for each stage and an estimate of the cost with Claude are in [docs/cost.md](docs/cost.md).

## 5. What would I change next?

1. **Run it with Claude,** on the development questions first, and grade 40 answers by hand to check the judge. The number
   to beat is 12 of 18.
2. **Then drop the reranker,** unless it helps Claude. It takes more than half of the time.
3. **Collect real questions** from people who did not write the documents, and at least 200 of them.
4. **Try a larger corpus.** Word search and the reranker may start to pay off there. Today that is only a guess.
5. **Connect a company sign-in** in place of the demo tokens.

## Repository

```text
corpus/       89 documents with owner, roles and dates. One of them contains a planted attack.
gold/         a small star schema and its generator
src/answers/  the service, API, MCP server and command line
web/          the interface: React, TypeScript, Vite, nginx
evaluation/   questions, runner, scoring, comparison, CI gate, calibration, results
docs/         evaluation, guardrails, cost
```

MIT licence. The models are downloaded, not included; all three are under Apache 2.0.
