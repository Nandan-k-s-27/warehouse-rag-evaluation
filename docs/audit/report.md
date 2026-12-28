# Engineering audit report

28 December 2026. Branch `main`, base commit `3471bdf`. All changes are uncommitted.

## Verdict: APPROVED WITH RISKS

> This report describes the first round. Section 9 records the follow-up, which replaces sections 6 to 8 where
> they differ: the database tests and the retrieval gate have since run and passed.

No P0 was found and the four P1 findings are addressed, one of them only partly. **Do not merge before the
integration tests and the retrieval gate have passed:** Docker was not running, so nothing was tested against a
real database.

## 1. Executive summary

| Area | Assessment |
|---|---|
| Overall | Disciplined, well-tested code. The weak spot was understanding questions: some were answered with a wrong figure. |
| Architecture | Sound layering and no top-level import cycles. Some private-field access and duplicated audit writing remain. |
| Security | No injection or role-filter bypass found (by reading; not tested against a database). Fixed: guard gaps, settings errors that printed key fragments, Compose ignoring operator tokens and limits. |
| Performance | Fixed: unbounded queueing of questions and a slow scan of oversized input. Word search will not scale well (deferred). |
| Testing | Unit tests went from 265 to 714, coverage from 81% to 85%. Integration behaviour is unverified. |

## 2. Issue summary

Six discovery agents produced 48 findings after merging duplicates. Two validators added 2, and rejected none
(they narrowed several and lowered ratings). Post-fix audits also found defects introduced by the fixes (section 4).

| Severity | Found | Fixed | Partly fixed | Deferred |
|---|---|---|---|---|
| P0 | 0 | 0 | 0 | 0 |
| P1 | 4 | 3 | 1 | 0 |
| P2 | 11 | 11 | 0 | 0 |
| P3 | 25 | 18 | 1 | 6 |
| P4 | 10 | 3 | 1 | 6 |
| Total | 50 | 35 | 3 | 12 |

## 3. Issue details

Root causes, sources and status per finding are in `issues.md`. Tests are in `tests/test_*_regressions.py`,
`tests/test_periods.py` and `web/src/App.test.tsx`. "Passed" means an auditor who did not write the fix checked it
against fakes and unit tests.

| ID | Sev | Business impact | Fix | Files | Tests | Audit |
|---|---|---|---|---|---|---|
| A01 | P1 | Wrong figure for a date range | Unread date words decline | periods | routing, periods | passed |
| A02 | P1 | Whole year shown for a quarter or half | Same rule | periods | routing, periods | passed |
| A05 | P1 | All-city total for an unknown place or channel | Every word must be accounted for | routing | routing | passed; symbols ignored |
| A07 | P1 | One measure shown as another | Same rule | routing | routing | partly (R1) |
| A03, A04 | P2 | Wrong period or year | Date-word rule | periods | routing | passed |
| A06 | P2 | Exclusion answered as inclusion | Word rule | routing | routing | passed; symbols ignored |
| A09 | P2 | Partial total read as full period | Covered range added to the sentence | metrics/catalog | metrics | passed, fake database |
| A10 | P2 | Date ranges rejected as identity numbers | ISO dates masked | guards | guards | passed |
| A11 | P3 | Identity numbers evade the check | Extra joins when a context word or `_` is present | guards | guards | partly (R3) |
| A13 | P2 | One request could use 35 s of CPU | Length checked first | service | guards | passed |
| A20 | P2 | Unproven gain reads as proven | Separate results per split | evaluation | evaluation | passed |
| B01 | P2 | Revoked documents still served on Azure | `ingest` publishes | cli | azure_cli | passed, fake Azure |
| B02 | P2 | Outage gave 500 and aborted evaluations | Errors wrapped and recorded | azure, run | azure_cli, evaluation | passed |
| B05 | P2 | A burst stalled the whole API | At most 8 questions at once, else 503 | api | api_ops | passed, fake service |
| B07 | P2 | Operator tokens and limits ignored in Docker | Settings passed through | compose, ci | azure_cli | passed, config only |
| A08 | P3 | False "no store" messages | Message removed | routing | routing | passed |
| A12 | P3 | "ID:" switched the phone check off | Exemption narrowed | guards | guards | passed |
| A14 | P3 | Dates off by a day before 05:30 IST | Default `Asia/Kolkata` | config, limits, compose | guards | passed |
| A16 | P3 | Setting above 4000 had no effect | Capped at 4000 | config | guards | passed |
| A17, A18, A19 | P3 | No retry, misleading timeout, stale answer | UI state and messages | web | App.test | passed |
| A21, A22, A23, A24 | P3 | Misleading evaluation records and baselines | Corrected | evaluation | evaluation | passed |
| B04 | P3 | Hung Azure held threads | Timeouts, no HTTP-status retries | azure | azure_cli | passed (R6) |
| B11 | P3 | Errors could not be diagnosed | Stack logged without foreign messages | api, logs | api_ops | passed |
| B12 | P3 | Audit rows disagreed between paths | `not_found`; MCP rows left out of health | mcp_server | cli_factory | passed |
| B15 | P3 | Ready while vectors were incompatible | `/readyz` checks the model family | api | api_ops | passed, fake pool |
| B21, B22, N1 | P3 | Unreadable logs and errors; key fragments printed | JSON logs, named settings, input hidden | logs, cli, config | api_ops, azure_cli | passed |
| A15 | P4 | Malformed body gave 500 | 422 without echo | api | api_ops | passed |
| B23, N2 | P4 | Cost document was wrong | Text corrected | docs/cost.md | none (text) | passed |
| B24 | P4 | Clients never closed | Closed on shutdown; other items deferred | api | api_ops | partly |

## 4. Verification history

- **First audit:** failed the new routing (policy questions declined, a new P1), the new guard (amount lists
  flagged), a masked identity number, lost natural questions, outage runs used as baselines and MCP health rows.
- **Second audit:** failed amount lists and policy questions that name a period; also noted that an empty app
  password had become the public default.
- **Third check:** all three passed. It found that "number of" counted as a context word. The coordinator fixed that
  in one line with tests; **no auditor re-checked this last change.**
- One existing assertion was changed: MCP `MetricError` status in `tests/test_cli_factory.py`, `refused` to
  `not_found`, to match the service. Two assertions for `question_id` were added there.

## 5. Code changes

- **Components:** question routing and period parsing, guards, metrics, API, logging, MCP, Azure search, CLI,
  evaluation, web UI, Compose, CI, cost document, `.env.example`.
- **Dependencies:** none added or removed. Released evaluation results and stored outputs are unchanged.
- **Structure:** the router's word lists were replaced by two rules: date words must be read, and metric words must
  be accounted for.

### Behaviour changes to know about

- More questions are declined, including "March to May 2026", "H1 FY27", "March '25", "for the financial year 2026"
  and questions with unexplained words. An auditor's first sample lost 16 of about 68 correct answers; the examples
  it listed were then restored, but the rate on real questions is unknown.
- Metric answers for partly covered periods, including the current month, say what the data covers.
- A ninth simultaneous question gets 503.
- With Azure, `ingest` writes to the index, and throttled requests are no longer retried.
- A `.env` file now takes effect under Compose. Setting `ANSWERS_API_TOKENS` replaces the demo tokens.
- A question length setting above 4000 stops startup. The default timezone is Indian time.
- 422 responses no longer echo the input. All logs are JSON.

## 6. Test results

| Check | Baseline | Final |
|---|---|---|
| Ruff lint and format | pass | pass |
| mypy strict | 59 files, pass | 65 files, pass |
| Unit tests | 265 passed | 714 passed, 0 failed |
| Coverage | 81% | 85% |
| Integration tests | not run | **not run: 35 error without Docker** |
| Web tests | 7 passed | 14 passed |
| Web build and type check | pass | pass |
| `docker compose config` | not run | pass |
| Retrieval gate and app startup on Postgres | not run | **not run** |

Fixers and an auditor found the routes of all 50 evaluation questions unchanged with the local embedder. That is not
the gate, and the first routing prototype's author had seen the held-out questions.

## 7. Remaining risks

| ID | Sev | Risk |
|---|---|---|
| R1 | P2 | Still answered with a figure, as before the audit: forecasts ("How much net revenue will we make this month?" gives actuals), "from March 2026" (March only), two measures at once (one answered). |
| R2 | P3 | Punctuation is ignored: "(-Pune)" gives Pune only, "revenue / store" gives the total. "Is it refunded today?" gives the refunds total. |
| R3 | P3 | Numbers joined by `, / |` with no context word are not detected, as before. Mixed separators and 15-digit cards are not detected. A list with "card" or "call" nearby can still be wrongly blocked. |
| R4 | P3 | Some policy and natural questions are declined or sent to documents. |
| R5 | P3 | The Claude router does not use the new rules and was not tested for these problems. |
| R6 | P4 | Azure `publish` and Entra ID sign-in keep SDK default retries. |

**Deferred:** B03 (Azure ranking depth) and B06 (word search scaling) need real measurements. B08 and B09 (cost of
failed or slow paid calls) matter once paid models are used. B10 (`error` audit status) needs a migration. B16 (CI
misses preprocessing changes) needs regenerated stored outputs. B17 and B18 (CDN script, image digests) need
downloads and deployment changes. B13, B14, B19 and B20 are low impact.

**Untested:** anything against Postgres, Azure, Claude or Voyage; container build and run; the UI in a real browser;
load at realistic scale; dependency versions against advisory databases.

## 8. Next steps

1. Start Docker, then run `uv run pytest -m integration`, `uv run answers setup` and `uv run python -m evaluation.gate`.
2. Run `docker compose up --build` and try the README demo.
3. Review the diff, especially `routing.py`, then commit.
4. Decide on R1, and collect real questions to measure over-declining.

## 9. Follow-up

**Retrieval gate.** It had failed since the first release: the BM25 query counted every occurrence as chunk length,
while the released results had counted distinct words. The measured formula is restored.

| Finding | Result |
|---|---|
| A07, R1 | Forecasts, "from March 2026" alone and two measures in one question are declined. |
| R2 | "(-Pune)", "revenue / store" and "is it ..." no longer give a total. |
| A11 | Mixed separators (with a word such as "card") and 15-digit cards are found. Numbers joined by `, / |` with no such word still pass, because they look like lists of amounts. |
| B08 | A paid call that timed out is counted at its reserved amount. |
| B09 | Claude calls stop after 40 s with one retry. A question that needs two slow calls can still pass 90 s. |
| B10 | Failed requests are logged as `error`. Needs migration 004 (`answers setup` or `answers migrate`). |
| B13, B14, B24 | One router warm-up, one audit-log writer, public methods, `spacy` and `starlette` declared. No search for dead code was made. |
| B16 | A CI job compares the local models with the stored outputs. The gate still does not go through `AnswerService`. |
| B17, B18 | API docs scripts at exact versions, container images by digest. |
| B19 | The spaCy vocabulary is renewed after 100,000 words. |
| B03 | Open. Changing Azure's search depth needs an Azure index to measure the effect. |
| B06 | Open. Word search needs counts over all visible chunks; no measurement at scale was made. |
| B20 | Will not fix. Ingestion is all or nothing on purpose: saving part of it would expose a half-updated index. |

**Checks:** ruff, mypy and all tests, including the database tests and the model comparison, pass. The stack was
built and started with Compose; a metric question, a document question, a forecast and a database outage behaved as
expected. **Not checked:** this round had no second auditor, and nothing ran against Azure, Claude or Voyage.

