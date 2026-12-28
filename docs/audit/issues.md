# Issue tracker

Status after the follow-up of 28 December 2026. See the last section of `report.md`.
43 fixed, 4 partly fixed, 2 open, 1 will not be fixed.
Sources: AR architecture, QA, SEC security, PF performance, EC edge cases, CQ code quality.
Severities are the validated ones. No candidate was rejected; validators narrowed A04, A11 and several ratings.

## Answer correctness, guards, evaluation and web

| ID | Sev | Status | Plan | Sources | Finding |
|---|---|---|---|---|---|
| A01 | P1 | FIXED, unit-verified | fix | QA1 EC1 | `periods.py`: a range whose first end has no year ("March to May 2026", "1 March to 15 April 2026") silently becomes the last month or day. |
| A02 | P1 | FIXED, unit-verified | fix | EC2 QA1 | `periods.py`: "FY27 Q2", "H1 FY27", "quarter 1 FY27", "2025 Q1", "Q1 and Q2 FY27", "Q1-Q2 FY27" widen or narrow silently. |
| A03 | P2 | FIXED, unit-verified | fix | EC3 | `periods.py`: "same quarter last year", "last quarter of 2026", "last month of 2025", "compared with the month before" are misread. |
| A04 | P2 | FIXED, unit-verified | fix | EC4 | `periods.py`: "March '25", "March 25", "Mar-25", "March of 2025", "March 1999" use the current year. |
| A05 | P1 | FIXED, unit-verified | fix | QA2 EC7 | `routing.py`: unknown places, stores, channels and regions are dropped and a wider total is returned ("Nagpur net revenue", "online", "West region", "Pune vs Nagpur"). |
| A06 | P2 | FIXED, unit-verified | fix | EC6 | `routing.py` `_LEFT_OUT`: "not Pune", "all cities but Pune" and similar return Pune only. |
| A07 | P1 | FIXED | fix | QA3 EC8 | `routing.py`: other measures or breakdowns are answered with one metric total ("units returned" gives units sold; "by city", "highest", "forecast"). |
| A08 | P3 | FIXED, unit-verified | fix | EC12 QA2 | `routing.py`: false "There is no store in ..." messages ("for laptops", "compared", "Andheri", which is a seeded store). |
| A09 | P2 | FIXED, unit-verified | fix | QA4 EC5 | `metrics/catalog.py`: a partly covered period (FY25, current month) is labelled as the full period. |
| A10 | P2 | FIXED, unit-verified | fix | QA5 | `guards.py`: ISO date ranges ("2025-10-01 - 2025-11-30") are rejected as identity numbers. |
| A11 | P3 | PARTLY FIXED | fix | SEC2 | `guards.py`: phone, card, PAN and Aadhaar pass with separators such as `_ , / ( )` and en dash. |
| A12 | P3 | FIXED, unit-verified | fix | SEC3 | `guards.py`: "ID:", "Ticket #" and similar switch the phone check off. |
| A13 | P2 | FIXED, unit-verified | fix | PF2 | `service.ask`: the personal-data scan runs before the length limit; 4000 x U+FDFA costs about 39 s of CPU. |
| A14 | P3 | FIXED, unit-verified | fix | QA11 EC9 | `config.py`: default business timezone is UTC for Indian order dates. |
| A15 | P4 | FIXED, unit-verified | fix | EC13 | `api.py`: lone surrogate or NaN in the body gives 500, not 422. |
| A16 | P3 | FIXED, unit-verified | fix | CQ10 | `api.py` `AskRequest` caps at 4000 while the setting allows 10000. |
| A17 | P3 | FIXED, unit-verified | fix | QA12 EC14 CQ8 PF | `web/src/App.tsx`: a failed source load is cached and never retried. |
| A18 | P3 | FIXED, unit-verified | fix | CQ8 EC10 | `web/src/api.ts`: a timeout is reported as "the API is not running". |
| A19 | P3 | FIXED, unit-verified | fix | EC11 | `web/src/App.tsx`: an old answer stays under a newly edited question. |
| A20 | P2 | FIXED, unit-verified | fix | QA6 | `evaluation/compare.py`: p-value and gained/lost pool development and held-out questions. |
| A21 | P3 | FIXED, unit-verified | fix | CQ4 | `evaluation/run.py` `run_info` records `router_model: null` for Claude routing. |
| A22 | P3 | FIXED, unit-verified | fix | QA9 | `evaluation/run.py`: answers not judged for budget reasons count as incorrect. |
| A23 | P3 | FIXED, unit-verified | fix | QA10 | `evaluation/compare.py`: a stopped or partial run can become the baseline. |
| A24 | P3 | FIXED, unit-verified | fix | AR9 | With reranking off, the report still says "Hybrid and reranker". |

## Platform, security, performance and structure

| ID | Sev | Status | Plan | Sources | Finding |
|---|---|---|---|---|---|
| B01 | P2 | FIXED, unit-verified | fix | AR1 QA8 SEC5 | Azure backend: `ingest` and `setup` never publish, so revoked or deleted documents are still served. |
| B02 | P2 | FIXED, unit-verified | fix | AR2 QA7 CQ3 | Azure SDK errors are not wrapped in `SearchError` (500, not 503); the evaluation run also dies on search or database errors. |
| B03 | P3 | OPEN | defer | AR3 | Azure merges 50 neighbours and ignores `search_depth`. |
| B04 | P3 | FIXED, unit-verified | fix | PF7 | Azure client uses default timeouts and retries; `/readyz` holds a lock meanwhile. |
| B05 | P2 | FIXED, unit-verified | fix | PF1 AR11 | No admission control: many concurrent document questions stall the API, including `/healthz`. |
| B06 | P4 | OPEN | defer | AR5 PF3 | `hybrid.sql` word search reads every visible chunk and cannot use the GIN index. |
| B07 | P2 | FIXED, unit-verified | fix | SEC1 CQ9 | `compose.yaml` ignores operator tokens, limits and most `.env` settings; demo tokens stay on. |
| B08 | P3 | FIXED | defer | SEC4 PF4 EC10 | `limits.reserve`: a failed or timed-out paid call settles at USD 0. |
| B09 | P3 | PARTLY FIXED | defer | PF4 EC10 | Claude timeouts and retries outlast the 90 s client and proxy limits. |
| B10 | P3 | FIXED | defer | CQ1 AR8 | A failed request is logged as `refused` if it cost money, otherwise not at all. |
| B11 | P3 | FIXED, unit-verified | fix | CQ2 | Unhandled and backend errors are logged without traceback or message. |
| B12 | P3 | FIXED, unit-verified | fix | CQ7 AR7 | Three audit-log writers have drifted (`not_found` vs `refused`; MCP rows counted in `daily_health`). |
| B13 | P4 | FIXED | defer | AR4 CQ6 | `service.py` copies router warm-up through private state (no finite check); paid models detected by module name. |
| B14 | P4 | FIXED | defer | AR6 CQ7 | `api.py` reads private fields of the service and searcher. |
| B15 | P3 | FIXED, unit-verified | fix | AR10 | The Postgres embedding-family check runs only at startup, not in `/readyz`. |
| B16 | P3 | PARTLY FIXED | defer | CQ5 AR12 | CI cannot detect model preprocessing changes; the gate bypasses `AnswerService`. |
| B17 | P3 | FIXED | defer | SEC6 | `/docs` loads unpinned CDN script, on by default. |
| B18 | P4 | FIXED | defer | SEC7 | Container images are pinned by tag only. |
| B19 | P4 | FIXED | defer | PF5 | spaCy vocabulary grows without bound. |
| B20 | P4 | WON'T FIX | defer | PF6 | Ingest loses all embeddings if one batch fails. |
| B21 | P3 | FIXED, unit-verified | fix | CQ11 | Uvicorn and standard-library logs are not JSON and lack the request id. |
| B22 | P3 | FIXED, unit-verified | fix | CQ12 | CLI says "Invalid settings" without naming the setting. |
| B23 | P4 | FIXED, unit-verified | fix | CQ13 | `docs/cost.md` understates the spend reservation. |
| B24 | P4 | PARTLY FIXED | fix | CQ14 AR13 PF8 | Duplicated or dead code, undeclared `spacy` and `starlette`, clients never closed by the API. |

## Found during validation

| ID | Sev | Status | Plan | Sources | Finding |
|---|---|---|---|---|---|
| N1 | P3 | FIXED, unit-verified | fix | validator | Invalid settings print fragments of API keys (`serve`, `mcp`, evaluation). |
| N2 | P4 | FIXED, unit-verified | fix | validator | `docs/cost.md` says every paid call is reserved; Voyage ingest and the judge are not. |
