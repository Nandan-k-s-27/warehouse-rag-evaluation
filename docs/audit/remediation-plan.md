# Remediation plan (awaiting approval)

50 confirmed findings: 0 P0, 4 P1, 11 P2, 25 P3, 10 P4. Proposed: fix 38, defer 12. Details are in `issues.md`.

## Fixers and file ownership

| Fixer | Findings | Files |
|---|---|---|
| 1 Question understanding | A01–A08 | `periods.py`, `routing.py` |
| 2 Guards and metrics | A09–A14, A16 | `guards.py`, `metrics/catalog.py`, `service.py`, `config.py`, `.env.example` |
| 3 API and operations | A15, B05, B11, B12, B15, B21, B24 (client closing), N1 | `api.py`, `logs.py`, `mcp_server.py`, `config.py` (after fixer 2) |
| 4 Azure, CLI, evaluation, docs | B01, B02, B04, B07, B22, B23, N2, A20–A24 | `retrieval/azure.py`, `cli.py`, `evaluation/`, `compose.yaml`, `docs/cost.md` |
| 5 Web | A17–A19 | `web/src/` |

Each fixer writes a failing regression test first, then the fix. Fixers 1, 4 and 5 run in parallel with 2; 3 starts after 2.
Two new auditors then review the diff and rerun everything.

## Routing and period fix (A01–A08)

Replace the word lists with two conservative rules:
1. Every date-like word must belong to a parsed period, or the question is declined.
2. Every word of a metric question must be accounted for, or the question is declined or sent to documents.

The validator's prototype left the outcome of all 50 evaluation questions unchanged and passed the existing
period and routing phrasings. Limits of that evidence:
- It will decline more chatty real questions, and 50 questions cannot measure how many.
- The validator had read the held-out questions before writing the word lists, so "held-out unchanged" is not independent proof.
- The CI gate has not been run on it.
- The Claude router does not use this code and is not fixed by it.

## Needs your decision

1. **`compose.yaml` (B07):** pass `.env` settings through and allow the demo tokens to be replaced.
2. **Default timezone (A14):** change from UTC to `Asia/Kolkata`.
3. **Question length setting (A16):** cap at 4000. A deployment set higher would no longer start.

## Deferred

| ID | Why |
|---|---|
| B03, B06 | Need real Azure or Postgres ranking measurements; a change could move released scores. |
| B08, B09 | Matter only with paid models, which have never run against the real service. |
| B10 | Needs a database migration. |
| B16 | Needs the stored evaluation outputs to be regenerated. |
| B17, B18 | Need downloads for hashes or digests, and a deployment change. |
| B13, B14, B19, B20 | Low practical impact. |

The undeclared `spacy` and `starlette` dependencies (part of B24) are also deferred, as they change `uv.lock`.

## Verification

Ruff, mypy, unit tests (baseline 265 passed), web tests (baseline 7 passed) and build.
The 35 integration tests, the retrieval gate and app startup need Docker. Without it, the verdict can be no better
than "approved with risks".
