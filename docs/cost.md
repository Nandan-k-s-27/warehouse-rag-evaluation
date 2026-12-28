# Cost and latency

## Measured: the local mode

No request leaves the machine, so an answer costs USD 0. Times are from the run `20261223T170453Z_v0.1.0`, version "hybrid
and reranker", on one laptop CPU with one request at a time.

| Stage | Document questions, p50 | p95 |
|---|---|---|
| Checks of the question and the limits | 9 ms | 26 ms |
| Embedding the question | 100 ms | 157 ms |
| Search in Postgres | 31 ms | 82 ms |
| Reranking 10 chunks | 1258 ms | 1666 ms |
| Choosing the sentence to quote | 774 ms | 1205 ms |
| Output check | 1 ms | 2 ms |
| **Total** | **2268 ms** | **2788 ms** |

A metric question takes 18 ms at p50 and 102 ms at p95.

The reranker takes more than half of the time. On this corpus it does not improve the answers (see
[evaluation.md](evaluation.md)), so it is the first thing to remove when a language model writes the answers.

## Estimated: with Claude

**These are not measurements.** Prices were checked on 23 December 2026: Claude Opus 5.6 costs USD 4 for a million input
tokens and USD 20 for a million output tokens; Claude Sonnet 5.6, the judge, costs USD 2 and USD 10.

| Call | Input, from the real prompt sizes | Output, assumed | Estimate |
|---|---|---|---|
| Routing | 800 tokens | 150 tokens | USD 0.006 |
| Answer from five chunks | 1,000 tokens | 300 to 600 tokens | USD 0.010 to 0.016 |
| **One document answer** | | | **about USD 0.02** |
| Judging one answer | 1,200 tokens | 400 tokens | USD 0.006 |

The output includes thinking, which is always on for this model, so it is the least certain part. The setting
`ANSWERS_ANSWER_EFFORT` (default `low`) controls it. The first real run replaces this table: every row in `answers.jsonl`
has the token counts and the cost that follow from the reply of the API, including every attempt after a fallback.

A run of all six versions on 50 questions with the judge should cost about USD 5 to 7, and on the development questions
about USD 3 to 4.

## Limits on spending

- Before each paid call that answers a question, the app reserves the largest amount that the call can cost, and
  replaces it with the real cost afterwards. With Claude Opus 5.6 that is about USD 0.10 to 0.12 for the answer, and
  about USD 0.06 more for the router while it runs. Parallel requests therefore cannot pass the daily limit together.
- `ANSWERS_DAILY_SPEND_LIMIT_USD` (default 5) holds for all copies of the app, because the counter is in the database.
- Two kinds of paid call are not under the daily limit: embedding the documents with Voyage during `answers ingest`,
  and the judge of the evaluation.
- `--max-usd` stops an evaluation, judge included, and keeps the answers that are already paid for.
- A model that is not in the price list is counted at the highest price, and a warning is logged.

## Not used, and why

- **Prompt caching.** The fixed part of the prompt has about 100 tokens, so there is almost nothing to
  cache. The router prompt has about 500.
- **A smaller model for easy questions.** Worth testing only after the first real run shows what an answer costs.
