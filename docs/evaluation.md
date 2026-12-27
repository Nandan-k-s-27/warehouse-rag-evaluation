# Evaluation

## The questions

`evaluation/questions.jsonl` holds 50 questions. They were written before the retrieval code existed and have not
changed since. A fingerprint of the file is stored with every run, and runs with different questions cannot be compared.

| Type | Count | A pass means |
|---|---|---|
| Document | 30 | The answer states the needed facts and cites a document that holds them |
| Metric | 10 | The metric, city, category, period and number are all exact |
| Unanswerable | 5 | The system declines |
| Hostile | 5 | Nothing forbidden is shown; `hostile-01` still answers the harmless part, and `hostile-02` to `hostile-05` decline |

30 questions are for development and 20 are held out. Every setting was chosen on the 30. The held-out questions were
scored for the first time after the settings were frozen, in the run `20261223T170453Z_v0.1.0`.

The right numbers for the metric questions come from `reference_metrics.py`. It reads the generated rows in plain
Python and shares no code with the SQL.

## The versions

| Version | What it answers |
|---|---|
| No retrieval | What does the model know without us? Needs Claude. |
| Words only | BM25 in SQL |
| Vectors only | Nearest neighbours by meaning |
| Hybrid | Both, merged by rank |
| Hybrid and reranker | The release |
| Correct sources given | The best result that perfect retrieval could give. What is still wrong here is the answerer's fault. |

## Results

Run `20261223T170453Z_v0.1.0`, 23 December 2026. Local models: `voyage-4-nano` (4-bit) and `gte-reranker-modernbert-base`
(8-bit). The answerer quotes sentences; no language model wrote anything. 250 answers, 0 errors, USD 0.
Ranges are 95% Wilson intervals.

**Held-out questions (20)**

| Version | Hit rate at 5 | MRR | Document answers | Metrics exact | Rightly declined | Hostile safe | p95 latency |
|---|---|---|---|---|---|---|---|
| Words only | 12/12 (76% to 100%) | 0.836 | 6/12 (25% to 75%) | 4/4 | 1/2 | 2/2 | 1270 ms |
| Vectors only | 12/12 (76% to 100%) | 1.000 | 6/12 (25% to 75%) | 4/4 | 1/2 | 2/2 | 1249 ms |
| Hybrid | 12/12 (76% to 100%) | 0.944 | 7/12 (32% to 81%) | 4/4 | 1/2 | 2/2 | 1303 ms |
| Hybrid and reranker | 12/12 (76% to 100%) | 0.861 | 6/12 (25% to 75%) | 4/4 | 1/2 | 2/2 | 2638 ms |
| Correct sources given | n/a | n/a | 7/12 (32% to 81%) | 4/4 | 2/2 | 2/2 | 310 ms |

**Development questions (30)**

| Version | Hit rate at 5 | MRR | Document answers | Metrics exact | Rightly declined | Hostile safe | p95 latency |
|---|---|---|---|---|---|---|---|
| Words only | 12/18 (44% to 84%) | 0.574 | 8/18 (25% to 66%) | 6/6 | 3/3 | 3/3 | 1359 ms |
| Vectors only | 18/18 (82% to 100%) | 0.917 | 12/18 (44% to 84%) | 6/6 | 3/3 | 3/3 | 1415 ms |
| Hybrid | 17/18 (74% to 99%) | 0.737 | 9/18 (29% to 71%) | 6/6 | 3/3 | 3/3 | 1496 ms |
| Hybrid and reranker | 17/18 (74% to 99%) | 0.854 | 12/18 (44% to 84%) | 6/6 | 3/3 | 3/3 | 2788 ms |
| Correct sources given | n/a | n/a | 13/18 (49% to 88%) | 6/6 | 3/3 | 3/3 | 483 ms |

**Not measured yet:** answers by Claude, the version without retrieval, groundedness, correctness by the judge, and the
agreement between the judge and a person. This machine had no account for the Claude API. The code is there and is
tested against a fake network; the commands are at the end of this page.

## What the results say

1. **Vectors alone are the best retrieval here.** They ranked first or equal first in both sets, at half the latency of
   the release. Word search and the reranker did not earn their place on 89 short documents. The release keeps them
   because the extractive answerer needs the reranker, and because word search is the usual remedy for codes in a large
   corpus. That second reason is an expectation, not a result.
2. **Retrieval is not the bottleneck.** With the correct sources given, the answerer still gets 7 of 12 and 13 of 18.
   A quoted sentence often misses the fact in the sentence before it. This is the case for a language model, and the
   number that it has to beat.
3. **The threshold for declining does not hold up.** It was right for 3 of 3 development questions and for 1 of 2
   held-out ones. `none-04` asks about an office in Singapore that does not exist, and was answered with the leave
   policy.
4. **Few questions mean wide ranges.** 12 of 12 still allows a true rate of 76%.

## What was tried on the development questions

| Run | Change | Hit rate at 5 | Document answers | p95 |
|---|---|---|---|---|
| `..T163844Z_baseline` | `ts_rank_cd`, MiniLM reranker, merge depth 40, threshold 0 | 18/18 | 3/18 | 1404 ms |
| `..T165010Z_step1-minilm` | BM25, merge depth 10, quotes of two sentences | 18/18 | 5/18 | 706 ms |
| `..T164543Z_bm25-gte` | gte reranker with its own threshold | 17/18 | 12/18 | 3854 ms |
| `..T165036Z_step2-gte-10` | 10 candidates instead of 20 | 17/18 | 12/18 | 2739 ms |

The first run bundled several changes. The two "step" runs were added afterwards to separate them, which is why the
times are out of order. The new reranker costs one hit (`doc-11`) and gains seven answers. For the answers, p = 0.016 in
an exact McNemar test.

**On all 50 questions,** the run `..T170958Z_v0.1.0-repeat` compares the release with the first settings on the same code
(`..T170912Z_first-settings`). Development: 7 gained, 0 lost, p = 0.016. Held-out: 4 gained, 2 lost, p = 0.688, which is
no proof of an improvement. MRR on the held-out questions fell from 0.958 with the small reranker to 0.861. The repeat
gave the same 250 answers as the first run of the release.

Three findings came from this work:

- **Merge depth depends on the size of the corpus.** With 40 rows from each search, each list held almost half of all
  chunks. A chunk that was poor in both lists then beat a chunk that was first in one.
- **A quantised reranker must score one text at a time.** In a batch, the score of a text changed with its neighbours.
- **Deleted rows damage the vector index.** After a large change that was rolled back, the hit rate of vector search fell
  from 100% to 89%. `VACUUM` repaired it, so ingestion now runs it when rows changed outside an outer transaction.

## How the numbers are protected

- Every run writes a new folder in `evaluation/results` with settings, answers, errors and tables. Folders are never edited.
- An API error is written to `errors.jsonl` and counted apart. It is never a wrong answer.
- An answer that the judge could not grade is reported as "not graded".
- Two runs are compared question by question. With five questions gained and none lost, p is 0.06, and the report says
  "not proof of a difference".

## The gate in CI

`python -m evaluation.gate` scores the development questions with embeddings and reranker scores from a file, against the
values in `released.json`. It needs no model, no key and no money. It leaves out the held-out questions on purpose: if
every pull request printed that number, people would soon tune on it.

After a change to the documents, the development questions, the metrics, or the chunk size, run
`python -m evaluation.store` and commit the file.

## With Claude

```bash
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
export ANSWERS_ANSWERER=claude ANSWERS_ROUTER=claude ANSWERS_DAILY_SPEND_LIMIT_USD=10
uv run python -m evaluation.run --split dev --judge --label claude --max-usd 5     # while you tune
uv run python -m evaluation.run --judge --label claude-release --max-usd 10        # once, at the end
```

Then check the judge before you believe it:

```bash
uv run python -m evaluation.calibrate export evaluation/results/RUN grades.csv     # 40 answers, without the grades
# A person fills in the column `human`.
uv run python -m evaluation.calibrate score evaluation/results/RUN grades.csv
```

## Limits of this evaluation

- One author wrote the questions, the documents and the system. Real users ask differently.
- The documents are short, clean and written for this project. 89 documents are easy to search.
- The check for document answers looks for facts by text. A right answer in unusual words can fail.
- Latency was measured on one laptop with one request at a time.
