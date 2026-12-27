# Changelog

This project follows [Semantic Versioning](https://semver.org). Every release names the evaluation run behind it.

## 0.1.0 (2026-12-23)

First version. Evaluation run: `evaluation/results/20261223T170453Z_v0.1.0`.

- Nine metrics in parameterised SQL, checked against a second calculation in plain Python.
- Hybrid retrieval in one SQL query: BM25 and vectors, merged by rank, with role and date filters inside.
- Two answerers: one that quotes a source word for word and needs no account, and one with Claude and citations.
- An output check for personal data, limits on requests and spending, and a log without questions or answers.
- An API, a small interface, a read-only MCP server, and Azure AI Search as a second search backend.
- 50 fixed questions, six versions to compare, a regression gate in CI, and a calibration tool for the judge.
