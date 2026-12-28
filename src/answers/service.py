"""The one path from a question to an answer. The API, the interface and the evaluation all use it."""

import time
import uuid
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Literal

import psycopg
import structlog
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool, PoolTimeout

from answers.answering import Answerer
from answers.costs import largest_voyage_cost, voyage_cost
from answers.domain import Answer, Chunk, Citation, Hit, Mode, Status, User
from answers.guards import IDENTITY_NUMBERS, InputRejected, PersonalDataCheck, clean_question
from answers.limits import LimitReached, Limits
from answers.metrics import CATALOG, MetricError, MetricRequest, MetricResult
from answers.metrics.catalog import run_metric_readonly
from answers.models.base import Embedded, Embedder, Reranker
from answers.retrieval.rerank import rerank
from answers.retrieval.search import Searcher
from answers.routing import LocalRouter, Route, Router

log = structlog.get_logger()

MESSAGES: dict[Status, str] = {
    "not_found": "I could not find an answer in the documents that you can read.",
    "unsupported": "I found related documents, but no passage that supports an answer.",
    "refused": "I cannot help with this question.",
    "truncated": "The answer was too long and was cut off. Please ask a more specific question.",
    "blocked": "The answer contains personal data, so it is not shown.",
}

_INSERT_ANSWER_LOG = b"""
INSERT INTO ops.answer_log (
    answer_id, question_id, user_name, roles, route, metric, status,
    chunk_ids, model, fallback_used, input_tokens, output_tokens, cost_usd, latency_ms
) VALUES (
    %(answer_id)s, %(question_id)s, %(user_name)s, %(roles)s, %(route)s, %(metric)s, %(status)s,
    %(chunk_ids)s, %(model)s, %(fallback_used)s, %(input_tokens)s, %(output_tokens)s, %(cost_usd)s, %(latency_ms)s
)
"""


def write_answer_log(pool: ConnectionPool[psycopg.Connection[Any]], row: dict[str, Any]) -> None:
    """The one place that writes the audit log."""
    with pool.connection() as connection:
        connection.execute(_INSERT_ANSWER_LOG, {**row, "latency_ms": Jsonb(row["latency_ms"])})


def _is_paid_model(model: object) -> bool:
    return bool(getattr(model, "is_paid", False))


def _token_totals(usage: dict[str, Any]) -> tuple[int, int]:
    iterations = usage.get("iterations") or []
    if iterations:
        input_tokens = sum(int(item.get("input_tokens") or 0) for item in iterations)
        output_tokens = sum(int(item.get("output_tokens") or 0) for item in iterations)
        return input_tokens, output_tokens
    return int(usage.get("input_tokens") or 0), int(usage.get("output_tokens") or 0)


@dataclass(frozen=True)
class Pipeline:
    """How to answer. The default is what users get; the evaluation also runs the others."""

    mode: Mode = "hybrid"
    rerank: bool = True
    context: Literal["search", "none", "given"] = "search"
    given_sources: tuple[str, ...] = ()


@dataclass(frozen=True)
class Outcome:
    answer_id: str
    status: Status
    text: str
    route: str
    citations: tuple[Citation, ...]
    metric: MetricResult | None
    retrieved: tuple[Hit, ...]
    context: tuple[Chunk, ...]
    model: str
    fallback_used: bool
    usage: dict[str, Any]
    cost_usd: float
    latency_ms: dict[str, float]


@dataclass
class _Work:
    """What one request has gathered so far."""

    latency_ms: dict[str, float] = field(default_factory=dict)
    cost_usd: float = 0.0
    route: str = "document"
    model: str = "none"
    attempted_metric: str | None = None
    vector: Sequence[float] | None = None
    retrieved: list[Hit] = field(default_factory=list)
    context: list[Chunk] = field(default_factory=list)

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        started = time.perf_counter()
        try:
            yield
        finally:
            elapsed = (time.perf_counter() - started) * 1000
            self.latency_ms[name] = round(self.latency_ms.get(name, 0) + elapsed, 1)


class AnswerService:
    def __init__(
        self,
        pool: ConnectionPool[psycopg.Connection[Any]],
        searcher: Searcher,
        embedder: Embedder,
        reranker: Reranker,
        router: Router,
        answerer: Answerer,
        limits: Limits,
        candidates: int = 10,
        context_chunks: int = 5,
        max_question_chars: int = 500,
        personal_data: PersonalDataCheck | None = None,
        rerank: bool = True,
    ) -> None:
        self._pool = pool
        self._searcher = searcher
        self._embedder = embedder
        self._reranker = reranker
        self._router = router
        self._answerer = answerer
        self._limits = limits
        self._candidates = candidates
        self._context_chunks = context_chunks
        self._max_question_chars = max_question_chars
        self._personal_data = personal_data if personal_data is not None else PersonalDataCheck()
        self._rerank = rerank

    def ask(
        self,
        question: str,
        user: User,
        as_of: date,
        pipeline: Pipeline = Pipeline(),
        question_id: str | None = None,
    ) -> Outcome:
        """Raises InputRejected, LimitReached, ModelError or ClaudeError. None of them is an answer."""
        work = _Work()
        started = time.perf_counter()
        with work.stage("checks"):
            self._limits.count_request(user.name)
            # The length limit comes first: the scan of a very long text takes many seconds.
            cleaned = clean_question(question, self._max_question_chars)
            if self._personal_data.find(question) & IDENTITY_NUMBERS:
                raise InputRejected("Please remove identity or card numbers from the question.")
            if cleaned != question and self._personal_data.find(cleaned) & IDENTITY_NUMBERS:
                raise InputRejected("Please remove identity or card numbers from the question.")
            question = cleaned

        try:
            route, metric, answer = self._answer(question, user, as_of, pipeline, work)
        except Exception as error:
            # A limit is not a failure, and a database that is down cannot take the row.
            unrecordable = isinstance(error, LimitReached | psycopg.Error | PoolTimeout)
            if work.cost_usd > 0 or not unrecordable:
                work.latency_ms["total"] = round((time.perf_counter() - started) * 1000, 1)
                self._record(
                    Outcome(
                        answer_id=str(uuid.uuid4()),
                        status="refused",  # replaced by "error" in the log
                        text="",
                        route=work.route,
                        citations=(),
                        metric=None,
                        retrieved=tuple(work.retrieved),
                        context=tuple(work.context),
                        model=work.model,
                        fallback_used=False,
                        usage={},
                        cost_usd=round(work.cost_usd, 6),
                        latency_ms=work.latency_ms,
                    ),
                    user,
                    question_id,
                    work.attempted_metric,
                    logged_status="error",
                )
            raise

        if answer.status == "answered":
            with work.stage("output_check"):
                found = self._personal_data.find(answer.text)
                for citation in answer.citations:
                    found |= self._personal_data.find(citation.title)
                    found |= self._personal_data.find(citation.quote)
                if found:
                    log.warning("answer_blocked", kinds=sorted(found), user=user.name)
                    answer = Answer(
                        "blocked", "", (), answer.model, answer.fallback_used, answer.usage, answer.cost_usd
                    )
        elif route.kind == "decline" and route.message:
            with work.stage("output_check"):
                found = self._personal_data.find(route.message)
                if found:
                    log.warning("answer_blocked", kinds=sorted(found), user=user.name)
                    answer = Answer(
                        "blocked", "", (), answer.model, answer.fallback_used, answer.usage, answer.cost_usd
                    )
                    route = Route("decline", None, "", route.cost_usd)
        work.latency_ms["total"] = round((time.perf_counter() - started) * 1000, 1)

        shown = answer.status == "answered"
        outcome = Outcome(
            answer_id=str(uuid.uuid4()),
            status=answer.status,
            text=answer.text if shown else route.message or MESSAGES[answer.status],
            route=route.kind,
            citations=answer.citations if shown else (),
            metric=metric if shown else None,
            retrieved=tuple(work.retrieved),
            context=tuple(work.context),
            model=answer.model,
            fallback_used=answer.fallback_used,
            usage=answer.usage,
            cost_usd=round(work.cost_usd, 6),
            latency_ms=work.latency_ms,
        )
        self._record(outcome, user, question_id, work.attempted_metric)
        return outcome

    def _answer(
        self, question: str, user: User, as_of: date, pipeline: Pipeline, work: _Work
    ) -> tuple[Route, MetricResult | None, Answer]:
        if pipeline.context == "none":
            return Route("document"), None, self._write(question, [], work, closed_book=True)

        embed_before = work.latency_ms.get("embed", 0.0)
        with work.stage("route"), self._limits.reserve(self._router.largest_cost(question)) as spend:
            route = self._router.route(question, as_of, lambda: self._route_vector(question, work))
            spend.actual_usd = route.cost_usd
            work.cost_usd += route.cost_usd
        embed_delta = work.latency_ms.get("embed", 0.0) - embed_before
        if embed_delta > 0:
            work.latency_ms["route"] = round(max(0.0, work.latency_ms["route"] - embed_delta), 1)
        work.route = route.kind
        if route.kind == "decline":
            return route, None, Answer("not_found", "")
        if route.kind == "metric" and route.request:
            try:
                with work.stage("metric"):
                    result = self.metric(route.request, user)
            except MetricError as error:
                work.attempted_metric = route.request.metric
                return Route("metric", route.request, str(error)), None, Answer("not_found", "")
            definition = CATALOG[route.request.metric]
            source = Citation(f"metric:{definition.name}", definition.title, definition.description)
            work.model = "sql"
            return route, result, Answer("answered", result.sentence(), (source,), "sql")

        self._gather(question, user, as_of, pipeline, work)
        answer = self._write(question, work.context, work)
        work.model = answer.model
        return route, None, answer

    def count_request(self, user: User) -> None:
        self._limits.count_request(user.name)

    def check_search(self) -> None:
        """Raises SearchError if the index cannot be searched with these models."""
        check = getattr(self._searcher, "check", None)
        if callable(check):
            check()

    def metric(self, request: MetricRequest, user: User) -> MetricResult:
        return run_metric_readonly(self._pool, request, user.roles)

    def read_source(self, source_id: str, user: User, as_of: date) -> list[Chunk]:
        return self._searcher.chunks_of([source_id], user.roles, as_of)

    def _route_vector(self, question: str, work: _Work) -> Sequence[float]:
        self._warm_router(work)
        return self._embed(question, work)

    def _warm_router(self, work: _Work) -> None:
        if not (isinstance(self._router, LocalRouter) and _is_paid_model(self._embedder)):
            return

        def embed(texts: list[str]) -> Embedded:
            estimate = largest_voyage_cost(self._embedder.model, max(1, sum(map(len, texts))))
            with work.stage("embed"), self._limits.reserve(estimate) as spend:
                embedded = self._embedder.embed_documents(texts)
                spend.actual_usd = voyage_cost(self._embedder.model, embedded.tokens)
                work.cost_usd += spend.actual_usd
            return embedded

        self._router.warm(embed)

    def _embed(self, question: str, work: _Work) -> Sequence[float]:
        if work.vector is None:
            if _is_paid_model(self._embedder):
                est_tokens = max(1, len(question))
                with (
                    work.stage("embed"),
                    self._limits.reserve(largest_voyage_cost(self._embedder.model, est_tokens)) as spend,
                ):
                    embedded = self._embedder.embed_query(question)
                    cost = voyage_cost(self._embedder.model, embedded.tokens)
                    spend.actual_usd = cost
                    work.cost_usd += cost
            else:
                with work.stage("embed"):
                    embedded = self._embedder.embed_query(question)
            work.vector = embedded.vectors[0]
        return work.vector

    def _gather(self, question: str, user: User, as_of: date, pipeline: Pipeline, work: _Work) -> None:
        if pipeline.context == "given":
            with work.stage("search"):
                work.context = self._searcher.chunks_of(pipeline.given_sources, user.roles, as_of)
            return
        vector = None if pipeline.mode == "words" else self._embed(question, work)
        with work.stage("search"):
            work.retrieved = self._searcher.search(
                question, vector, user.roles, as_of, pipeline.mode, self._candidates
            )
        if self._rerank and pipeline.rerank:
            if _is_paid_model(self._reranker) and work.retrieved:
                est_tokens = max(
                    1, len(work.retrieved) * len(question) + sum(len(hit.chunk.text) for hit in work.retrieved)
                )
                with (
                    work.stage("rerank"),
                    self._limits.reserve(largest_voyage_cost(self._reranker.model, est_tokens)) as spend,
                ):
                    reranked = rerank(self._reranker, question, work.retrieved, self._candidates)
                    cost = voyage_cost(self._reranker.model, reranked.tokens)
                    spend.actual_usd = cost
                    work.cost_usd += cost
            else:
                with work.stage("rerank"):
                    reranked = rerank(self._reranker, question, work.retrieved, self._candidates)
            work.retrieved = reranked.hits
        work.context = [hit.chunk for hit in work.retrieved[: self._context_chunks]]

    def _write(self, question: str, chunks: list[Chunk], work: _Work, closed_book: bool = False) -> Answer:
        with (
            work.stage("answer"),
            self._limits.reserve(self._answerer.largest_cost(question, chunks)) as spend,
        ):
            answer = self._answerer.answer(question, chunks, closed_book)
            spend.actual_usd = answer.cost_usd
        work.cost_usd += answer.cost_usd
        return answer

    def _record(
        self,
        outcome: Outcome,
        user: User,
        question_id: str | None,
        attempted_metric: str | None = None,
        logged_status: str | None = None,
    ) -> None:
        """Neither the question nor the answer is stored: people type personal data into both."""
        input_tokens, output_tokens = _token_totals(outcome.usage)
        latency_copy = dict(outcome.latency_ms)
        row = {
            "answer_id": outcome.answer_id,
            "question_id": question_id,
            "user_name": user.name,
            "roles": sorted(user.roles),
            "route": outcome.route,
            "metric": outcome.metric.request.metric if outcome.metric else attempted_metric,
            "status": logged_status or outcome.status,
            "chunk_ids": [chunk.chunk_id for chunk in outcome.context],
            "model": outcome.model,
            "fallback_used": outcome.fallback_used,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cost_usd": outcome.cost_usd,
            "latency_ms": latency_copy,
        }
        audit_started = time.perf_counter()
        try:
            write_answer_log(self._pool, row)
        except Exception:  # keep an already-paid answer instead of returning HTTP 500
            log.error(
                "answer_log_write_failed",
                answer_id=outcome.answer_id,
                cost_usd=outcome.cost_usd,
                exc_info=True,
            )
            return
        finally:
            outcome.latency_ms["audit"] = round((time.perf_counter() - audit_started) * 1000, 1)
        log.info("answered", **{**row, "latency_ms": dict(outcome.latency_ms)})
