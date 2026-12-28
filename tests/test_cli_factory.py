"""Non-integration tests for models, ingest pipeline, db helpers, limits, service, factory, logs, and surfaces."""

import hashlib
import logging
import os
import types
from collections.abc import Iterator, Sequence
from contextlib import ExitStack, contextmanager
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any

import httpx2 as httpx
import numpy as np
import psycopg
import pytest
from fastapi.testclient import TestClient
from mcp import Client
from psycopg_pool import PoolTimeout
from pydantic import SecretStr
from typer.testing import CliRunner

from answers import cli, db, factory, logs
from answers.api import MAX_BODY_BYTES, create_app
from answers.config import DIMENSIONS, Settings, TokenEntry
from answers.domain import Answer, Chunk, Citation, Document, Hit, User
from answers.ingest.pipeline import _vacuum, ingest
from answers.limits import LimitReached, Limits
from answers.mcp_server import build_server
from answers.metrics import MetricError, MetricRequest, MetricResult
from answers.models import local as local_models
from answers.models.base import Embedded, ModelError, Scored
from answers.models.stored import StoredOutputs, _missing
from answers.models.voyage import MAX_RERANK_DOCS, VoyageClient, VoyageEmbedder, VoyageReranker
from answers.retrieval.search import SearchError
from answers.routing import Route
from answers.service import AnswerService, _token_totals
from tests.conftest import ROOT

TODAY = date(2026, 12, 15)
USER = User("alice", frozenset({"staff"}))
TOKEN = "secret-token"
TOKEN_HASH = hashlib.sha256(TOKEN.encode()).hexdigest()


def _auth() -> dict[str, str]:
    return {"Authorization": f"Bearer {TOKEN}"}


def _fake_pool(
    execute: Any = None,
) -> Any:
    class FakeCursor:
        def __init__(self, res: Any) -> None:
            self._res = res

        def fetchone(self) -> Any:
            return self._res

    class FakeConn:
        def __enter__(self) -> Any:
            return self

        def __exit__(self, *_: object) -> None:
            pass

        def transaction(self) -> Any:
            return self

        def execute(self, sql: Any, params: Any = None) -> Any:
            if execute is not None:
                return execute(sql, params)
            return FakeCursor((1, 10))

    class FakePool:
        @contextmanager
        def connection(self, **_: Any) -> Iterator[FakeConn]:
            yield FakeConn()

    return FakePool()


# --- models: local, stored, voyage


def test_local_embedder_zero_norm_non_finite_and_batch_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(ValueError, match="batch_size"):
        local_models.LocalEmbedder(tmp_path, batch_size=0)

    class FakeEncoded:
        def __init__(self) -> None:
            self.ids = [1, 2]
            self.attention_mask = [1, 1]
            self.type_ids = [0, 0]

        def __len__(self) -> int:
            return len(self.ids)

    class FakeTok:
        def encode_batch(self, texts: list[str]) -> list[FakeEncoded]:
            return [FakeEncoded() for _ in texts]

    output_value = np.zeros((1, DIMENSIONS), dtype=np.float32)

    class FakeSession:
        def run(self, *_: Any) -> list[Any]:
            return [output_value]

    monkeypatch.setattr(local_models, "download", lambda *_: tmp_path)
    monkeypatch.setattr(local_models, "_session", lambda *_: FakeSession())
    monkeypatch.setattr(local_models, "_tokenizer", lambda *_: FakeTok())

    emb = local_models.LocalEmbedder(tmp_path)
    zero = emb.embed_query("hello")
    assert all(np.isfinite(zero.vectors[0]))

    output_value = np.full((1, DIMENSIONS), np.nan, dtype=np.float32)
    with pytest.raises(ModelError, match="non-finite"):
        emb.embed_query("hello")


def test_local_reranker_unknown_lazy_inputs_truncation_and_download_token_false(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(ValueError, match="unknown local reranker"):
        local_models.LocalReranker(tmp_path, "no-such-reranker")

    captured_kwargs: list[dict[str, Any]] = []

    def fake_dl(repo: str, filename: str, **kwargs: Any) -> str:
        captured_kwargs.append(kwargs)
        p = Path(kwargs["local_dir"]) / "file.bin"
        p.write_bytes(b"ok")
        return str(p)

    monkeypatch.setattr(local_models, "hf_hub_download", fake_dl)
    spec = local_models.ModelFiles("f", "repo", "rev", (("a.bin", "a.bin"),))
    local_models.download(spec, tmp_path)
    assert captured_kwargs
    assert captured_kwargs[0]["token"] is False

    seen_inputs: list[set[str]] = []

    class FakeEncoded:
        ids = [1] * local_models.MAX_RERANK_TOKENS
        attention_mask = [1] * local_models.MAX_RERANK_TOKENS
        type_ids = [0] * local_models.MAX_RERANK_TOKENS

        def __len__(self) -> int:
            return len(self.ids)

    class FakeTok:
        def encode(self, pair: tuple[str, str]) -> FakeEncoded:
            return FakeEncoded()

    class FakeSession:
        def get_inputs(self) -> list[Any]:
            return [types.SimpleNamespace(name="input_ids"), types.SimpleNamespace(name="attention_mask")]

        def run(self, _: Any, inputs: dict[str, Any]) -> list[Any]:
            seen_inputs.append(set(inputs))
            return [np.array([0.75], dtype=np.float32)]

    logged: list[str] = []
    monkeypatch.setattr(local_models, "download", lambda *_: tmp_path)
    monkeypatch.setattr(local_models, "_session", lambda *_: FakeSession())
    monkeypatch.setattr(local_models, "_tokenizer", lambda *_: FakeTok())
    monkeypatch.setattr(local_models.log, "warning", lambda event, **__: logged.append(event))

    reranker = local_models.LocalReranker(tmp_path, "gte-reranker-modernbert-base-int8")
    assert reranker.score("q", ["doc"]).scores == [pytest.approx(0.75)]
    assert seen_inputs == [{"input_ids", "attention_mask"}]  # token_type_ids skipped when unused
    assert "reranker_input_at_max_length" in logged


def test_stored_outputs_non_finite_and_missing_message(tmp_path: Path) -> None:
    msg = str(_missing("embedding"))
    assert "dev question" in msg
    assert "metric" in msg
    assert "Retrying will not fix this" in msg

    bad_vec = tmp_path / "bad_vec.npz"
    np.savez(
        bad_vec,
        embedding_model="voyage-4-nano-q4",
        reranker_model="gte",
        vector_keys=np.array(["k"]),
        vectors=np.array([[np.nan, 1.0]], dtype=np.float32),
        score_keys=np.array(["s"]),
        scores=np.array([1.0], dtype=np.float32),
    )
    with pytest.raises(ModelError, match=r"non-finite|finite"):
        StoredOutputs(bad_vec)

    bad_score = tmp_path / "bad_score.npz"
    np.savez(
        bad_score,
        embedding_model="voyage-4-nano-q4",
        reranker_model="gte",
        vector_keys=np.array(["k"]),
        vectors=np.array([[1.0, 0.0]], dtype=np.float32),
        score_keys=np.array(["s"]),
        scores=np.array([np.inf], dtype=np.float32),
    )
    with pytest.raises(ModelError, match="non-finite"):
        StoredOutputs(bad_score)


def test_voyage_validation_retry_after_jitter_cause_cap_and_close(monkeypatch: pytest.MonkeyPatch) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr("time.sleep", sleeps.append)
    monkeypatch.setattr("answers.models.voyage.secrets.randbelow", lambda _: 125)

    queue = [
        httpx.Response(429, headers={"retry-after": "999"}),
        httpx.Response(500),
        httpx.Response(200, json={"data": [{"index": 0, "embedding": [1.0]}], "usage": {"total_tokens": 1}}),
    ]
    with (
        VoyageClient("key", httpx.MockTransport(lambda _: queue.pop(0))) as client,
        pytest.raises(ModelError, match=str(DIMENSIONS)),
    ):
        VoyageEmbedder(client, "voyage-4-lite").embed_query("q")
    assert sleeps[0] == 30.0  # clamped Retry-After
    assert sleeps[1] == pytest.approx(2.125)  # 2**1 + 125/1000 jitter

    def boom(_: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("net down")

    with VoyageClient("key", httpx.MockTransport(boom), attempts=1) as client, pytest.raises(ModelError) as exc:
        client.post("/embeddings", {})
    assert isinstance(exc.value.__cause__, httpx.ConnectError)

    bad_payloads: list[httpx.Response] = [
        httpx.Response(200, text="not json"),
        httpx.Response(200, json=[1, 2]),
        httpx.Response(
            200,
            json={
                "data": [{"index": 0, "relevance_score": 0.1}, {"index": 0, "relevance_score": 0.2}],
                "usage": {"total_tokens": 1},
            },
        ),
        httpx.Response(
            200,
            json={"data": [{"index": 0, "relevance_score": "NaN"}], "usage": {"total_tokens": 1}},
        ),
        httpx.Response(
            200,
            json={"data": [{"index": 0, "relevance_score": 0.5}], "usage": {"total_tokens": True}},
        ),
    ]
    with VoyageClient("key", httpx.MockTransport(lambda _: bad_payloads.pop(0)), attempts=1) as client:
        for texts in (["a"], ["a"], ["a", "b"], ["a"], ["a"]):
            with pytest.raises(ModelError):
                VoyageReranker(client, "rerank-3-lite").score("q", texts)
        with pytest.raises(ModelError, match=str(MAX_RERANK_DOCS)):
            VoyageReranker(client, "rerank-3-lite").score("q", ["a"] * (MAX_RERANK_DOCS + 1))
    assert client._http.is_closed


# --- ingest pipeline


def test_pipeline_idle_embed_role_reorder_noop_and_vacuum_restore(monkeypatch: pytest.MonkeyPatch) -> None:
    doc = Document("d", "Title", "Ops", ("staff", "hr"), TODAY, None, "Hello world.")
    embed_statuses: list[Any] = []

    class FakeEmbedder:
        model = family = "m"

        def embed_documents(self, texts: Sequence[str]) -> Embedded:
            embed_statuses.append(conn.info.transaction_status)
            return Embedded([[1.0, 0.0] for _ in texts], 3)

    stored_rows: list[Any] = []
    executed: list[str] = []

    class FakeCursor:
        def __enter__(self) -> Any:
            return self

        def __exit__(self, *_: object) -> None:
            pass

        def executemany(self, sql: str, params: Any) -> None:
            executed.append(sql)

    class FakeConn:
        def __init__(self) -> None:
            self.autocommit = False
            self.in_tx = False
            self.info = types.SimpleNamespace(transaction_status=psycopg.pq.TransactionStatus.IDLE)

        @contextmanager
        def transaction(self) -> Iterator[None]:
            prev = self.info.transaction_status
            self.info.transaction_status = psycopg.pq.TransactionStatus.INTRANS
            try:
                yield
            finally:
                self.info.transaction_status = prev

        def cursor(self) -> FakeCursor:
            return FakeCursor()

        def execute(self, sql: str, params: Any = None) -> Any:
            executed.append(sql)
            if "SELECT chunk_id" in sql:
                return types.SimpleNamespace(fetchall=lambda: stored_rows)
            if "VACUUM" in sql:
                raise psycopg.OperationalError("vacuum denied")
            return types.SimpleNamespace(rowcount=0)

    conn = FakeConn()
    report = ingest(conn, [doc], FakeEmbedder(), 100)  # type: ignore[arg-type]
    assert embed_statuses == [psycopg.pq.TransactionStatus.IDLE]
    assert report.embedded == 1
    assert conn.autocommit is False  # restored even after vacuum OperationalError

    # Reordered roles only -> no-op (0 access_updated, no VACUUM).
    from answers.ingest.chunking import chunk_document
    from answers.ingest.pipeline import content_hash

    chunk = chunk_document(doc, 100)[0]
    stored_rows.append((chunk.chunk_id, content_hash(chunk), "m", doc.owner, ["hr", "staff"], TODAY, None))
    executed.clear()
    noop = ingest(conn, [doc], FakeEmbedder(), 100)  # type: ignore[arg-type]
    assert (noop.embedded, noop.access_updated, noop.deleted) == (0, 0, 0)
    assert all("VACUUM" not in s for s in executed)

    # Direct _vacuum error restores autocommit=True if caller started with autocommit=True.
    conn.autocommit = True
    _vacuum(conn)  # type: ignore[arg-type]
    assert conn.autocommit is True


# --- db helpers


def test_open_pool_options_and_migrate_checksum_and_grant_gating(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    class FakePoolCtor:
        @staticmethod
        def check_connection(*_: Any) -> None:
            pass

        def __new__(cls, url: str, **kwargs: Any) -> Any:
            captured.update(kwargs)
            return "pool"

    monkeypatch.setattr(db, "ConnectionPool", FakePoolCtor)
    db.open_pool("postgresql://u:p@h/d", default_read_only=True, prepare_threshold=5)
    assert "statement_timeout=10000" in captured["kwargs"]["options"]
    assert "default_transaction_read_only=on" in captured["kwargs"]["options"]
    assert captured["kwargs"]["prepare_threshold"] == 5

    with pytest.raises(ValueError, match="empty"):
        db.migrate("postgresql://u:p@h/d", "")

    migrations = sorted(f for f in (ROOT / "src/answers/db/migrations").iterdir() if f.name.endswith(".sql"))
    first_sql = migrations[0].read_text(encoding="utf-8")
    first_sum = hashlib.sha256(first_sql.encode("utf-8")).hexdigest()
    state: dict[str, Any] = {
        "rows": [
            (
                f.name,
                None if i == 0 else hashlib.sha256(f.read_text(encoding="utf-8").encode()).hexdigest(),
            )
            for i, f in enumerate(migrations)
        ],
        "role_exists": True,
        "updates": [],
    }
    grant_calls = 0

    class FakeConn:
        def __enter__(self) -> Any:
            return self

        def __exit__(self, *_: object) -> None:
            pass

        def transaction(self) -> Any:
            return self

        def execute(self, sql: Any, params: Any = None) -> Any:
            text = str(sql)
            if "SELECT name, checksum" in text:
                return state["rows"]
            if "UPDATE public.schema_migration SET checksum" in text:
                state["updates"].append(params)
            if "SELECT 1 FROM pg_roles" in text:
                return types.SimpleNamespace(fetchone=lambda: (1,) if state["role_exists"] else None)
            return types.SimpleNamespace(fetchone=lambda: None)

    monkeypatch.setattr(psycopg, "connect", lambda *_, **__: FakeConn())
    monkeypatch.setattr(db, "_grant", lambda *_, **__: nonlocal_inc())

    def nonlocal_inc() -> None:
        nonlocal grant_calls
        grant_calls += 1

    assert db.migrate("postgresql://u:p@h/d", "pw") == []
    assert state["updates"] == [(first_sum, migrations[0].name)]
    assert grant_calls == 1  # every run: a new password or a half-finished setup must be applied

    state["role_exists"] = False
    assert db.migrate("postgresql://u:p@h/d", "pw") == []
    assert grant_calls == 2

    state["rows"] = [(migrations[0].name, "badchecksum")]
    with pytest.raises(RuntimeError, match="changed after it was applied"):
        db.migrate("postgresql://u:p@h/d", "pw")


# --- limits


def test_limits_validation_rounding_and_settle_isolation() -> None:
    pool = _fake_pool()
    for bad in (float("nan"), float("inf"), -1.0):
        with pytest.raises(ValueError, match="finite and non-negative"):
            Limits(pool, 10, bad)
    limits = Limits(pool, 10, 5.0)
    for bad in (float("nan"), float("inf"), -0.1):
        with pytest.raises(ValueError, match="finite and non-negative"), limits.reserve(bad):
            pass

    settled: list[tuple[Decimal, Decimal]] = []

    def exec_fn(sql: Any, params: Any = None) -> Any:
        text = str(sql)
        if "SET reserved_usd = GREATEST" in text:
            settled.append((params[0], params[1]))
            return types.SimpleNamespace(fetchone=lambda: None)
        return types.SimpleNamespace(fetchone=lambda: (TODAY,))

    limits = Limits(_fake_pool(exec_fn), 10, 5.0)
    with limits.reserve(0.0000011) as r:
        r.actual_usd = 0.0000001
    assert settled[-1] == (Decimal("0.000002"), Decimal("0.000001"))

    with limits.reserve(0.01) as r:
        r.actual_usd = float("nan")
    assert settled[-1][1] == Decimal("0.010000")

    def boom_settle(sql: Any, params: Any = None) -> Any:
        if "SET reserved_usd = GREATEST" in str(sql):
            raise RuntimeError("settle db down")
        return types.SimpleNamespace(fetchone=lambda: (TODAY,))

    with pytest.raises(ValueError, match="primary"), Limits(_fake_pool(boom_settle), 10, 5.0).reserve(0.01):
        raise ValueError("primary")


# --- AnswerService


def _service(
    *,
    answer: Answer | None = None,
    route: Route | None = None,
    paid_embedder: bool = False,
    pool_exec: Any = None,
    daily_limit: float = 5.0,
    answerer_error: Exception | None = None,
) -> tuple[AnswerService, dict[str, int]]:
    calls = {"embed": 0, "rerank": 0, "recorded": 0}
    chunk = Chunk("doc#1", "doc", "Title", "Body text")

    def exec_fn(sql: Any, params: Any = None) -> Any:
        text = sql.decode() if isinstance(sql, bytes) else str(sql)
        if "INSERT INTO ops.answer_log" in text:
            calls["recorded"] += 1
        if pool_exec is not None:
            return pool_exec(sql, params)
        if "request_window" in text:
            return types.SimpleNamespace(fetchone=lambda: (1, 10))
        return types.SimpleNamespace(fetchone=lambda: (TODAY,))

    pool = _fake_pool(exec_fn)

    class Emb:
        model = "voyage-4-lite"
        family = "voyage-4"
        is_paid = paid_embedder

        def embed_documents(self, texts: Sequence[str]) -> Embedded:
            calls["embed"] += 1
            return Embedded([[1.0, 0.0] for _ in texts], 10)

        def embed_query(self, text: str) -> Embedded:
            calls["embed"] += 1
            return Embedded([[1.0, 0.0]], 5)

    class Rrk:
        model = "m"

        def score(self, q: str, texts: Sequence[str]) -> Scored:
            calls["rerank"] += 1
            return Scored([1.0 for _ in texts], 1)

    class Srch:
        def search(self, *_: Any) -> list[Hit]:
            return [Hit(chunk, 1.0)]

        def chunks_of(self, *_: Any) -> list[Chunk]:
            return [chunk]

    class Rtr:
        def route(self, *_: Any) -> Route:
            return route or Route("document", cost_usd=0.02)

        def largest_cost(self, q: str) -> float:
            return 0.05 if (route and route.cost_usd > 0) else 0.0

    class Ans:
        model = "claude-opus-5-6"

        def largest_cost(self, *_: Any) -> float:
            return 0.0

        def answer(self, *_: Any) -> Answer:
            if answerer_error is not None:
                raise answerer_error
            return answer or Answer("answered", "Safe", (Citation("doc#1", "Title", "Safe"),), "m", cost_usd=0.03)

    svc = AnswerService(pool, Srch(), Emb(), Rrk(), Rtr(), Ans(), Limits(pool, 100, daily_limit))
    return svc, calls


def test_service_pii_blocking_boilerplate_paid_limit_tokens_record_and_partial_cost() -> None:
    totals = _token_totals(
        {
            "input_tokens": 1,
            "output_tokens": 2,
            "iterations": [{"input_tokens": 10, "output_tokens": 3}, {"input_tokens": 5, "output_tokens": 4}],
        }
    )
    assert totals == (15, 7)

    # PII in quote -> blocked, cost preserved, citations cleared, metric cleared.
    svc, _ = _service(
        answer=Answer(
            "answered",
            "All clear.",
            (Citation("doc#1", "Title", "Email ira@personal.example"),),
            "m",
            cost_usd=0.04,
        )
    )
    out = svc.ask("hello", USER, TODAY)
    assert (out.status, out.citations, out.metric) == ("blocked", (), None)
    assert out.cost_usd == pytest.approx(0.06)
    assert "audit" in out.latency_ms

    # PII in citation title -> blocked.
    svc, _ = _service(
        answer=Answer("answered", "Ok.", (Citation("doc#1", "Call +91 98200 00101", "Safe"),), "m", cost_usd=0.01)
    )
    assert svc.ask("hello", USER, TODAY).status == "blocked"

    # PII in decline route message -> blocked and message cleared.
    svc, _ = _service(route=Route("decline", None, "Ask ira@personal.example", 0.01))
    decl = svc.ask("hello", USER, TODAY)
    assert decl.status == "blocked"
    assert "personal.example" not in decl.text

    # Boilerplate non-answered status skips output_check.
    svc, _ = _service(answer=Answer("not_found", "", (), "m"))
    nf = svc.ask("hello", USER, TODAY)
    assert "output_check" not in nf.latency_ms

    # Paid Voyage model with daily_limit=0 stops before calling embed_query.
    def no_budget(sql: Any, params: Any = None) -> Any:
        if "SET reserved_usd = reserved_usd" in str(sql):
            return types.SimpleNamespace(fetchone=lambda: None)
        return types.SimpleNamespace(fetchone=lambda: (1, 10))

    svc, calls = _service(paid_embedder=True, pool_exec=no_budget, daily_limit=0.0)
    with pytest.raises(LimitReached):
        svc.ask("hello", USER, TODAY)
    assert calls["embed"] == 0

    # _record DB failure does not drop a paid answer.
    def fail_audit(sql: Any, params: Any = None) -> Any:
        text = sql.decode() if isinstance(sql, bytes) else str(sql)
        if "INSERT INTO ops.answer_log" in text:
            raise psycopg.OperationalError("audit down")
        if "request_window" in text:
            return types.SimpleNamespace(fetchone=lambda: (1, 10))
        return types.SimpleNamespace(fetchone=lambda: (TODAY,))

    svc, _ = _service(pool_exec=fail_audit)
    assert svc.ask("hello", USER, TODAY).status == "answered"

    # Downstream error persists partial route cost.
    svc, calls = _service(route=Route("document", cost_usd=0.02), answerer_error=RuntimeError("boom"))
    with pytest.raises(RuntimeError, match="boom"):
        svc.ask("hello", USER, TODAY)
    assert calls["recorded"] == 1

    # attempted_metric recorded on MetricError.
    recorded_params: list[Any] = []

    def capture_audit(sql: Any, params: Any = None) -> Any:
        text = sql.decode() if isinstance(sql, bytes) else str(sql)
        if "INSERT INTO ops.answer_log" in text:
            recorded_params.append(params)
        if "request_window" in text:
            return types.SimpleNamespace(fetchone=lambda: (1, 10))
        return types.SimpleNamespace(fetchone=lambda: (TODAY,))

    req = MetricRequest(metric="net_revenue", start=date(2026, 7, 1), end=date(2026, 10, 1))
    svc, _ = _service(route=Route("metric", req, cost_usd=0.01), pool_exec=capture_audit)
    svc.metric = lambda *_: (_ for _ in ()).throw(MetricError("denied"))  # type: ignore[method-assign]
    out = svc.ask("revenue?", USER, TODAY)
    assert out.metric is None
    assert recorded_params
    assert recorded_params[-1]["metric"] == "net_revenue"


# --- factory & logs


def test_factory_shared_voyage_exit_stack_stored_cache_and_extractive_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for cfg in (
        Settings(_env_file=None, answerer="extractive", reranker="voyage"),
        Settings(
            _env_file=None,
            answerer="extractive",
            reranker="local",
            local_reranker="ms-marco-MiniLM-L6-v2-quint8",
        ),
    ):
        with pytest.raises(factory.ConfigurationError):
            factory.build_service(cfg, _fake_pool())

    cfg_off = Settings(_env_file=None, answerer="extractive").model_copy(update={"rerank_enabled": False})
    with pytest.raises(factory.ConfigurationError, match="RERANK_ENABLED"):
        factory.build_service(cfg_off, _fake_pool())

    closed: list[str] = []

    class FakeVoyage:
        def __init__(self, key: str) -> None:
            self.key = key

        def close(self) -> None:
            closed.append("voyage")

    class FakeAnthropic:
        def close(self) -> None:
            closed.append("anthropic")

    monkeypatch.setattr("answers.models.voyage.VoyageClient", FakeVoyage)
    monkeypatch.setattr(factory, "build_searcher", lambda *_, **__: object())
    monkeypatch.setattr(factory, "build_client", FakeAnthropic)
    voyage_cfg = Settings(
        _env_file=None,
        embeddings="voyage",
        reranker="voyage",
        voyage_api_key=SecretStr("vkey"),
        answerer="claude",
        router="claude",
    )
    with ExitStack() as stack:
        svc = factory.build_service(voyage_cfg, _fake_pool(), stack=stack)
        assert svc._embedder._client is svc._reranker._client  # type: ignore[attr-defined]
    assert set(closed) == {"voyage", "anthropic"}

    # _stored caches on (resolved_path, st_mtime_ns).
    npz = tmp_path / "scores.npz"
    for val in (1.0, 2.0):
        np.savez(
            npz,
            embedding_model="voyage-4-nano-q4",
            reranker_model="gte",
            vector_keys=np.array(["k"]),
            vectors=np.array([[val] + [0.0] * (DIMENSIONS - 1)], dtype=np.float32),
            score_keys=np.array(["s"]),
            scores=np.array([val], dtype=np.float32),
        )
        if val == 2.0:
            stat = npz.stat()
            os.utime(npz, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
            second = factory._stored(npz)
            assert second.scores["s"] == pytest.approx(2.0)
        else:
            first = factory._stored(npz)
            assert factory._stored(npz) is first
            assert first.scores["s"] == pytest.approx(1.0)


def test_logs_debug_clamps_noisy_loggers() -> None:
    logs.configure("DEBUG")
    for name in ("anthropic", "httpx", "httpx2", "httpcore", "urllib3", "presidio-analyzer", "azure"):
        assert logging.getLogger(name).level == logging.WARNING


# --- API (injected fake service, no TCP pool)


def test_api_security_headers_errors_limits_docs_readyz_and_malformed_tokens() -> None:
    called = {"source": 0}

    class FakeService:
        def __init__(self, error: Exception | None = None) -> None:
            self.error = error

        def ask(self, *_: Any) -> Any:
            if self.error:
                raise self.error
            raise AssertionError("not expected")

        def read_source(self, source_id: str, *_: Any) -> list[Chunk]:
            called["source"] += 1
            return []

    settings = Settings(
        _env_file=None,
        enable_docs=False,
        api_tokens={TOKEN_HASH: TokenEntry(user="alice", roles=("staff",))},
    )
    app = create_app(settings, FakeService())  # type: ignore[arg-type]
    with TestClient(app, raise_server_exceptions=False) as client:
        assert app.state.pool is None  # no TCP pool opened for fake service
        assert client.get("/docs").status_code == 404
        assert client.get("/redoc").status_code == 404
        assert client.get("/openapi.json").status_code == 404

        bad_id = client.get("/v1/sources/UPPER_CASE", headers=_auth())
        assert bad_id.status_code == 422
        assert called["source"] == 0

        missing = client.get("/v1/sources/no-such-doc", headers=_auth())
        assert missing.status_code == 404
        assert missing.headers["x-content-type-options"] == "nosniff"
        assert missing.headers["x-frame-options"] == "DENY"
        assert missing.headers["cache-control"] == "no-store"
        assert missing.headers["referrer-policy"] == "no-referrer"
        assert "default-src 'none'" in missing.headers["content-security-policy"]

        echoed = client.get("/healthz", headers={"X-Request-ID": "req-123_ok"})
        assert echoed.headers["x-request-id"] == "req-123_ok"
        replaced = client.get("/healthz", headers={"X-Request-ID": "bad id\n!"})
        assert replaced.headers["x-request-id"] != "bad id\n!"

        assert client.get("/readyz").status_code == 503
        assert client.get("/readyz").status_code == 503  # cached

        too_big = client.post(
            "/v1/ask", content="x" * (MAX_BODY_BYTES + 1), headers={**_auth(), "Content-Type": "application/json"}
        )
        assert too_big.status_code == 413

        # Streamed body exceeding limit without Content-Length header.
        def stream() -> Iterator[bytes]:
            yield b"a" * (MAX_BODY_BYTES + 10)

        streamed = client.post(
            "/v1/ask", content=stream(), headers={**_auth(), "Content-Type": "application/json"}
        )
        assert streamed.status_code == 413

        bad_cl = client.post(
            "/v1/ask",
            content=b"{}",
            headers={**_auth(), "Content-Length": "-5", "Content-Type": "application/json"},
        )
        assert bad_cl.status_code == 400

    for err, expected in (
        (SearchError("idx"), 503),
        (psycopg.OperationalError("db secret"), 503),
        (PoolTimeout("pool"), 503),
        (RuntimeError("internal secret"), 500),
    ):
        with TestClient(create_app(settings, FakeService(err)), raise_server_exceptions=False) as client:  # type: ignore[arg-type]
            resp = client.post("/v1/ask", json={"question": "hi"}, headers=_auth())
            assert resp.status_code == expected
            assert "secret" not in resp.text

    malformed = settings.model_copy(update={"api_tokens": {TOKEN_HASH: {"user": "alice", "roles": "staff"}}})
    with TestClient(create_app(malformed, FakeService()), raise_server_exceptions=False) as client:  # type: ignore[arg-type]
        resp = client.get("/v1/metrics", headers=_auth())
        assert resp.status_code == 500
        assert "Internal server error" in resp.text


# --- CLI


def test_cli_help_health_token_and_ask(monkeypatch: pytest.MonkeyPatch) -> None:
    runner = CliRunner()
    monkeypatch.setenv("ANSWERS_LOG_LEVEL", "INVALID_LEVEL")
    assert runner.invoke(cli.app, ["--help"]).exit_code == 0
    assert runner.invoke(cli.app, ["health", "--days", "-1"]).exit_code == 2
    assert runner.invoke(cli.app, ["token", "   ", "--role", "staff"]).exit_code == 1
    assert runner.invoke(cli.app, ["token", "alice", "--role", "BAD"]).exit_code == 1
    ok_tok = runner.invoke(cli.app, ["token", "alice", "--role", "staff"])
    assert ok_tok.exit_code == 0
    assert "ANSWERS_API_TOKENS" in ok_tok.output

    from answers.service import Outcome

    class FakeSvc:
        def ask(self, *_: Any) -> Outcome:
            req = MetricRequest(metric="net_revenue", start=date(2026, 7, 1), end=date(2026, 10, 1))
            return Outcome(
                "1", "answered", "[bold]answer[/bold]", "metric",
                (Citation("c#1", "T", "the quote"),),
                MetricResult(req, Decimal("1.00"), "inr", "SELECT 1 FROM gold.fact_order_line"),
                (), (), "sql", False, {}, 0.0, {"total": 12.0},
            )  # fmt: skip

    @contextmanager
    def fake_running(_: Settings) -> Iterator[FakeSvc]:
        yield FakeSvc()

    monkeypatch.delenv("ANSWERS_LOG_LEVEL")
    monkeypatch.setattr(cli, "_settings", lambda: Settings(_env_file=None))
    monkeypatch.setattr("answers.factory.running_service", fake_running)
    ask_ok = runner.invoke(cli.app, ["ask", "revenue?"])
    assert ask_ok.exit_code == 0
    assert "[bold]answer[/bold]" in ask_ok.output  # markup=False preserves literal brackets
    assert "the quote" in ask_ok.output
    assert "SELECT 1 FROM gold.fact_order_line" in ask_ok.output

    @contextmanager
    def failing_running(_: Settings) -> Iterator[Any]:
        raise psycopg.OperationalError("secret db")
        yield  # pragma: no cover

    monkeypatch.setattr("answers.factory.running_service", failing_running)
    ask_err = runner.invoke(cli.app, ["ask", "revenue?"])
    assert ask_err.exit_code == 1
    assert "secret db" not in ask_err.output


# --- MCP server


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.mark.anyio
async def test_mcp_server_roles_empty_warning_db_error_rate_limit_and_audit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(ValueError, match="invalid role"):
        build_server(_fake_pool(), ["BAD"])

    warnings: list[str] = []
    monkeypatch.setattr("answers.mcp_server.log.warning", lambda event, **__: warnings.append(event))
    async with Client(build_server(_fake_pool(), []), raise_exceptions=True) as client:
        assert (await client.list_tools()).tools == []
    assert "mcp_no_tools" in warnings

    # Mutating caller list after build_server must not change exposed tools.
    mutable = ["staff"]
    audit_rows: list[Any] = []
    mode: dict[str, Any] = {"fail": None, "calls": 0}

    def exec_fn(sql: Any, params: Any = None) -> Any:
        text = str(sql)
        if "INSERT INTO ops.answer_log" in text:
            audit_rows.append(params)
            return None
        if "INSERT INTO ops.request_window" in text:
            mode["calls"] += 1
            return types.SimpleNamespace(fetchone=lambda: (mode["calls"], 30))
        return types.SimpleNamespace(fetchone=lambda: (TODAY,))

    server = build_server(_fake_pool(exec_fn), mutable, requests_per_minute=3)
    mutable.append("finance")
    monkeypatch.setattr(
        "answers.mcp_server.run_metric",
        lambda conn, req, roles: (
            (_ for _ in ()).throw(mode["fail"])
            if mode["fail"] is not None
            else MetricResult(req, Decimal("12.34"), "inr", "SELECT 1")
        ),
    )

    async with Client(server, raise_exceptions=True) as client:
        tools = {t.name: t for t in (await client.list_tools()).tools}
        assert "gross_margin_percent" not in tools  # immutable copy ignored later append
        assert all("2025-01-01" not in (t.description or "") for t in tools.values())
        ok = await client.call_tool("net_revenue", {"start": "2026-07-01", "end": "2026-10-01"})
        assert ok.structured_content
        assert ok.structured_content["value_exact"] == "12.34"
        assert audit_rows[-1]["user_name"] == "mcp"
        assert audit_rows[-1]["status"] == "answered"
        assert audit_rows[-1]["question_id"] == "mcp:net_revenue"  # not a typed question

        mode["fail"] = MetricError("no orders")
        refused = await client.call_tool("net_revenue", {"start": "2026-07-01", "end": "2026-10-01"})
        assert refused.is_error
        assert audit_rows[-1]["status"] == "not_found"
        assert audit_rows[-1]["question_id"] == "mcp:net_revenue"

        mode["fail"] = psycopg.OperationalError("secret sql")
        err = await client.call_tool("net_revenue", {"start": "2026-07-01", "end": "2026-10-01"})
        assert err.is_error
        assert "secret sql" not in str(err.content)

        # 4th call exceeds requests_per_minute=3 -> ToolError.
        limited = await client.call_tool("net_revenue", {"start": "2026-07-01", "end": "2026-10-01"})
        assert limited.is_error
        assert "Too many" in str(limited.content)
