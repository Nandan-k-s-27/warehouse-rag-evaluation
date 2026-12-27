# Changelog

This project follows [Semantic Versioning](https://semver.org). Every release names the evaluation run behind it.

## Unreleased

- The interface is now React and TypeScript behind nginx, in place of Streamlit. The `ui` extra is gone.
- The local router declines a question that it cannot answer exactly, such as "before March 2026", "Q1 last year" or
  "excluding Pune". Before, it answered with the figure for March 2026, the whole year or Pune.
- `answers publish-azure` refuses to run on an empty table, which would have emptied the remote index.
- `answers ingest` and `publish-azure` print the reason for a failure, and `health` says when there is nothing yet.

## 0.1.0 (2026-12-23)

First version. Evaluation run: `evaluation/results/20261223T170453Z_v0.1.0`.

- Nine metrics in parameterised SQL, checked against a second calculation in plain Python.
- Hybrid retrieval in one SQL query: BM25 and vectors, merged by rank, with role and date filters inside.
- Two answerers: one that quotes a source word for word and needs no account, and one with Claude and citations.
- An output check for personal data, limits on requests and spending, and a log without questions or answers.
- An API, a small interface, a read-only MCP server, and Azure AI Search as a second search backend.
- 50 fixed questions, six versions to compare, a regression gate in CI, and a calibration tool for the judge.
