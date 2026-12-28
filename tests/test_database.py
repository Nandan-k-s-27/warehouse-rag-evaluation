"""What only a real Postgres can prove: access rules, SQL results, rights and limits."""

import random
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import date, timedelta
from typing import Any

import psycopg
import pytest
from psycopg_pool import ConnectionPool

from answers import db
from answers.config import Settings
from answers.domain import Mode
from answers.ingest import ingest, load_documents
from answers.ingest.pipeline import vector_literal
from answers.limits import LimitReached, Limits
from answers.metrics import CATALOG, MetricError, MetricRequest, run_metric
from answers.metrics.catalog import CATEGORIES, CITIES
from answers.models.stored import StoredEmbedder, StoredOutputs, key
from answers.retrieval.search import HYBRID_SQL, INDEX_SETTINGS, PostgresSearcher, SearchError
from evaluation.gate import RELEASED, failures, measure
from evaluation.questions import AS_OF, Question, load_questions
from evaluation.reference_metrics import reference_value
from gold.generate import GoldData

pytestmark = pytest.mark.integration
Pool = ConnectionPool[psycopg.Connection[Any]]
MODES: tuple[Mode, ...] = ("words", "vectors", "hybrid")


@pytest.fixture
def searcher(pool: Pool, stored: StoredOutputs) -> PostgresSearcher:
    return PostgresSearcher(pool, StoredEmbedder(stored).family, 10)


# --- ingestion


def test_ingestion_does_only_what_is_needed(database: Settings, stored: StoredOutputs) -> None:
    documents = load_documents(database.corpus_dir)
    embedder = StoredEmbedder(stored)
    with psycopg.connect(database.admin_database_url) as connection:
        again = ingest(connection, documents, embedder, database.chunk_tokens)
        assert (again.embedded, again.access_updated, again.deleted) == (0, 0, 0)
        try:
            closed = [replace(documents[0], allowed_roles=("hr",)), *documents[1:-1]]
            changed = ingest(connection, closed, embedder, database.chunk_tokens)
            assert (changed.embedded, changed.access_updated, changed.deleted) == (0, 1, 1)
        finally:
            ingest(connection, documents, embedder, database.chunk_tokens)


def test_vectors_from_another_model_are_refused(pool: Pool) -> None:
    with pytest.raises(SearchError, match="cannot be compared"):
        PostgresSearcher(pool, "another-family", 10).check()


# --- who may see what


def test_no_search_ever_returns_a_document_that_the_user_may_not_read(
    database: Settings, admin: psycopg.Connection[Any], searcher: PostgresSearcher, stored: StoredOutputs
) -> None:
    """Search for every chunk with its own text and vector: the strongest possible attempt to reach it."""
    rules = {d.source_id: d for d in load_documents(database.corpus_dir)}
    chunks = admin.execute("SELECT source_id, title, body FROM rag.chunk").fetchall()
    hidden_from_staff = 0
    for source_id, title, body in chunks:
        vector = stored.vectors[key("document", f"{title}\n{body}")].tolist()
        for mode in MODES:
            for hit in searcher.search(title, vector, {"staff"}, AS_OF, mode, 10):
                rule = rules[hit.chunk.source_id]
                assert "staff" in rule.allowed_roles
                assert rule.valid_from <= AS_OF
                assert rule.valid_to is None or rule.valid_to > AS_OF
        rule = rules[source_id]
        hidden_from_staff += "staff" not in rule.allowed_roles or (rule.valid_to or date.max) <= AS_OF
    assert hidden_from_staff >= 5  # otherwise this test proves nothing


def test_the_right_role_does_find_a_restricted_document(
    admin: psycopg.Connection[Any], searcher: PostgresSearcher, stored: StoredOutputs
) -> None:
    title, body = admin.execute(
        "SELECT title, body FROM rag.chunk WHERE source_id = 'pay-bands-2026' ORDER BY chunk_id LIMIT 1"
    ).fetchall()[0]
    vector = stored.vectors[key("document", f"{title}\n{body}")].tolist()
    for mode in MODES:
        hits = searcher.search(title, vector, {"hr"}, AS_OF, mode, 5)
        assert hits[0].chunk.source_id == "pay-bands-2026"
    assert searcher.chunks_of(["pay-bands-2026"], {"staff"}, AS_OF) == []


def test_the_policy_of_the_day_is_used(searcher: PostgresSearcher) -> None:
    def sources(day: date) -> set[str]:
        hits = searcher.search("returns policy electronics", None, {"staff"}, day, "words", 10)
        return {hit.chunk.source_id for hit in hits}

    assert "returns-policy-2026" in sources(AS_OF)
    assert "returns-policy-2025" not in sources(AS_OF)
    assert "returns-policy-2025" in sources(date(2025, 6, 1))


def test_strange_questions_are_only_text(searcher: PostgresSearcher) -> None:
    for text in ("'; DROP TABLE rag.chunk; --", "a & | ! ( :*", "%(roles)s", "the of and", "🙂"):
        searcher.search(text, None, {"staff"}, AS_OF, "words", 5)
    assert searcher.search("returns", None, {"staff"}, AS_OF, "words", 5)


# --- metrics


def test_every_metric_matches_a_calculation_without_sql(
    pool: Pool, gold_data: GoldData, database: Settings
) -> None:
    requests = [
        MetricRequest(**question.metric.model_dump(exclude={"value"}))
        for question in load_questions()
        if question.metric
    ]
    chance = random.Random(7)
    for metric in CATALOG:
        for _ in range(4):
            start = date(2025, 1, 1) + timedelta(days=chance.randrange(600))
            requests.append(
                MetricRequest(
                    metric=metric,
                    start=start,
                    end=start + timedelta(days=chance.randrange(20, 120)),
                    city=chance.choice([None, *CITIES]),
                    category=chance.choice([None, *CATEGORIES]),
                )
            )
    with pool.connection() as connection:
        for request in requests:
            result = run_metric(connection, request, {"staff", "finance", "store_manager"})
            assert result.value == reference_value(gold_data, request), request


def test_metric_refusals(pool: Pool) -> None:
    margin = MetricRequest(metric="gross_margin_percent", start=date(2026, 1, 1), end=date(2026, 2, 1))
    future = MetricRequest(metric="net_revenue", start=date(2030, 1, 1), end=date(2030, 2, 1))
    with pool.connection() as connection:
        with pytest.raises(MetricError, match="may not read"):
            run_metric(connection, margin, {"staff"})
        with pytest.raises(MetricError, match="no orders for that period"):
            run_metric(connection, future, {"staff"})


# --- rights and limits


@pytest.mark.parametrize(
    "statement",
    [
        "DELETE FROM gold.fact_order_line",
        "UPDATE rag.chunk SET allowed_roles = '{staff}'",
        "DELETE FROM ops.answer_log",
        "DROP TABLE rag.chunk",
        "CREATE TABLE rag.extra (id int)",
    ],
)
def test_the_app_cannot_change_data(pool: Pool, statement: str) -> None:
    with pool.connection() as connection, pytest.raises(psycopg.errors.InsufficientPrivilege):
        connection.execute(statement.encode())


def test_migrations_run_once(database: Settings, admin: psycopg.Connection[Any]) -> None:
    assert db.migrate(database.admin_database_url, "test") == []
    constraints = {
        row[0]
        for row in admin.execute(
            "SELECT conname FROM pg_constraint WHERE conrelid = 'ops.answer_log'::regclass"
        ).fetchall()
    }
    assert {"answer_log_route_check", "answer_log_status_check"} <= constraints


def test_a_loop_of_1000_requests_is_cut_off(pool: Pool) -> None:
    limits = Limits(pool, requests_per_minute=30, daily_limit_usd=5)
    accepted = 0
    waits: set[int] = set()
    for _ in range(1000):
        try:
            limits.count_request("loop")
            accepted += 1
        except LimitReached as error:
            waits.add(error.retry_after)
    assert all(1 <= wait <= 60 for wait in waits)
    assert 30 <= accepted <= 60  # 60 only if the minute changes during the test
    limits.count_request("somebody-else")


def test_parallel_requests_cannot_pass_the_spending_limit(pool: Pool, admin: psycopg.Connection[Any]) -> None:
    limits = Limits(pool, requests_per_minute=30, daily_limit_usd=0.10)

    def spend(_: int) -> bool:
        try:
            with limits.reserve(0.03) as reservation:
                reservation.actual_usd = 0.02
            return True
        except LimitReached:
            return False

    try:
        with ThreadPoolExecutor(8) as workers:
            paid = sum(workers.map(spend, range(40)))
        row = admin.execute("SELECT spent_usd, reserved_usd FROM ops.daily_spend").fetchone()
        assert row
        assert float(row[0]) == pytest.approx(0.02 * paid)
        assert row[0] <= 0.10
        assert row[1] == 0
    finally:
        admin.execute("DELETE FROM ops.daily_spend")
        admin.commit()


def test_a_failed_call_releases_its_reservation(pool: Pool, admin: psycopg.Connection[Any]) -> None:
    limits = Limits(pool, requests_per_minute=30, daily_limit_usd=1)
    try:
        with pytest.raises(RuntimeError), limits.reserve(0.5):
            raise RuntimeError
        assert admin.execute("SELECT spent_usd, reserved_usd FROM ops.daily_spend").fetchone() == (0, 0)
    finally:
        admin.execute("DELETE FROM ops.daily_spend")
        admin.commit()


# --- the index and the release gate


def test_the_vector_index_can_be_used_and_finds_the_same_chunks(
    database: Settings, admin: psycopg.Connection[Any], stored: StoredOutputs
) -> None:
    try:
        # Copies of the real chunks with noise: near each other, as real text is, but not equal.
        admin.execute("SELECT setseed(0.42)")
        admin.execute(
            """
            INSERT INTO rag.chunk (chunk_id, source_id, title, body, owner, allowed_roles, valid_from,
                                   content_hash, embedding_model, embedding)
            SELECT chunk_id || '-' || n, source_id, title, body, owner, allowed_roles, valid_from,
                   content_hash, embedding_model,
                   l2_normalize(embedding + (SELECT array_agg((random() - 0.5) * 0.06)::vector(1024)
                                             FROM generate_series(1, 1024) WHERE n > 0))
            FROM rag.chunk CROSS JOIN generate_series(1, 25) AS n
            """
        )
        admin.execute("ANALYZE rag.chunk")
        admin.prepare_threshold = None  # a prepared plan would ignore the settings below
        admin.execute(INDEX_SETTINGS)
        admin.execute("SET LOCAL enable_seqscan = off")  # at this size Postgres may prefer to read everything
        # Or filter by role first and sort what is left. Only the vector index gives the order without a sort.
        admin.execute("SET LOCAL enable_sort = off")

        def run(question: Question, prefix: str = "") -> list[tuple[Any, ...]]:
            parameters = {
                "question": question.question,
                "query_vector": vector_literal(stored.vectors[key("query", question.question)].tolist()),
                "roles": ["staff"],
                "as_of": AS_OF,
                "use_words": False,
                "use_vectors": True,
                "depth": 10,
                "limit": 10,
            }
            return admin.execute((prefix + HYBRID_SQL).encode(), parameters).fetchall()

        questions = load_questions("dev")
        assert "chunk_embedding" in str(run(questions[0], "EXPLAIN "))
        approximate = [{row[0] for row in run(question)} for question in questions]
        admin.execute("SET LOCAL enable_indexscan = off")
        assert "chunk_embedding" not in str(run(questions[0], "EXPLAIN "))
        exact = [{row[0] for row in run(question)} for question in questions]
        recall = sum(len(a & b) for a, b in zip(approximate, exact, strict=True)) / (10 * len(questions))
        assert recall >= 0.95
    finally:
        admin.rollback()
        with psycopg.connect(database.admin_database_url, autocommit=True) as connection:
            connection.execute("VACUUM (ANALYZE) rag.chunk")  # see `_vacuum` in the ingestion


def test_retrieval_is_not_worse_than_the_released_version(database: Settings) -> None:
    import json

    released = json.loads(RELEASED.read_text(encoding="utf-8"))
    assert failures(measure(database), released) == []


def test_a_failed_request_can_be_logged(admin: psycopg.Connection[Any]) -> None:
    admin.execute(
        """
        INSERT INTO ops.answer_log (answer_id, user_name, roles, route, status, chunk_ids, model,
                                    fallback_used, input_tokens, output_tokens, cost_usd, latency_ms)
        VALUES (gen_random_uuid(), 'u', '{staff}', 'document', 'error', '{}', 'none',
                false, 0, 0, 0, '{"total": 1}')
        """
    )
    row = admin.execute("SELECT max(error_percent) FROM ops.daily_health").fetchone()
    assert row
    assert row[0] > 0
