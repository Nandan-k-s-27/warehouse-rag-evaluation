"""Build the parts from the settings."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

import anthropic
import psycopg
from psycopg_pool import ConnectionPool

from answers.answering import Answerer, ClaudeAnswerer, ExtractiveAnswerer
from answers.claude import build_client
from answers.config import Settings
from answers.db import open_pool
from answers.limits import Limits
from answers.models.base import Embedder, Reranker
from answers.retrieval.search import PostgresSearcher, Searcher
from answers.routing import ClaudeRouter, LocalRouter, Router
from answers.service import AnswerService

if TYPE_CHECKING:
    from answers.models.stored import StoredOutputs
    from answers.models.voyage import VoyageClient

_MINILM_RERANKER = "ms-marco-MiniLM-L6-v2-quint8"


class ConfigurationError(Exception):
    """A setting is missing or does not fit with another one."""


def _register_close(stack: ExitStack | None, target: object) -> None:
    if stack is None:
        return
    close = getattr(target, "close", None)
    if callable(close):
        stack.callback(close)


def _voyage(settings: Settings) -> VoyageClient:
    from answers.models.voyage import VoyageClient

    if settings.voyage_api_key is None:
        raise ConfigurationError("set ANSWERS_VOYAGE_API_KEY to use the Voyage models")
    return VoyageClient(settings.voyage_api_key.get_secret_value())


@cache
def _stored_at(path: Path, mtime_ns: int) -> StoredOutputs:  # noqa: ARG001
    from answers.models.stored import StoredOutputs

    return StoredOutputs(path)


def _stored(path: Path) -> StoredOutputs:
    resolved = path.resolve()
    return _stored_at(resolved, resolved.stat().st_mtime_ns)


def build_embedder(settings: Settings, client: VoyageClient | None = None) -> Embedder:
    if settings.embeddings == "voyage":
        from answers.models.voyage import VoyageEmbedder

        return VoyageEmbedder(client if client is not None else _voyage(settings), settings.voyage_embedding_model)
    if settings.embeddings == "stored":
        from answers.models.stored import StoredEmbedder

        return StoredEmbedder(_stored(settings.stored_scores))
    from answers.models.local import LocalEmbedder

    return LocalEmbedder(settings.model_dir)


def build_reranker(settings: Settings, client: VoyageClient | None = None) -> Reranker:
    if settings.reranker == "voyage":
        from answers.models.voyage import VoyageReranker

        return VoyageReranker(client if client is not None else _voyage(settings), settings.voyage_rerank_model)
    if settings.reranker == "stored":
        from answers.models.stored import StoredReranker

        return StoredReranker(_stored(settings.stored_scores))
    from answers.models.local import LocalReranker

    return LocalReranker(settings.model_dir, settings.local_reranker)


def build_searcher(
    settings: Settings,
    pool: ConnectionPool[psycopg.Connection[Any]],
    family: str,
    stack: ExitStack | None = None,
) -> Searcher:
    if settings.search_backend == "azure":
        from answers.retrieval.azure import AzureSearcher, connect

        azure_client = connect(settings)
        _register_close(stack, azure_client)
        azure_searcher = AzureSearcher(azure_client, family=family)
        azure_searcher.check()
        return azure_searcher
    searcher = PostgresSearcher(pool, family, settings.search_depth)
    searcher.check()
    return searcher


def build_service(
    settings: Settings,
    pool: ConnectionPool[psycopg.Connection[Any]],
    client: anthropic.Anthropic | None = None,
    stack: ExitStack | None = None,
) -> AnswerService:
    if settings.answerer == "extractive":
        if not settings.rerank_enabled:
            raise ConfigurationError("the extractive answerer needs ANSWERS_RERANK_ENABLED=true")
        if settings.reranker == "voyage":
            raise ConfigurationError(
                "the extractive answerer needs ANSWERS_RERANKER=local or stored: its threshold fits that model"
            )
        if (
            settings.reranker == "local"
            and settings.local_reranker == _MINILM_RERANKER
            and "extractive_threshold" not in settings.model_fields_set
        ):
            raise ConfigurationError(
                f"the extractive answerer with {_MINILM_RERANKER} needs an explicit "
                "ANSWERS_EXTRACTIVE_THRESHOLD override"
            )
    if client is None and "claude" in (settings.answerer, settings.router):
        client = build_client()
        _register_close(stack, client)
    voyage_client: VoyageClient | None = None
    if "voyage" in (settings.embeddings, settings.reranker):
        voyage_client = _voyage(settings)
        _register_close(stack, voyage_client)
    embedder = build_embedder(settings, voyage_client)
    reranker = build_reranker(settings, voyage_client)

    router: Router
    if settings.router == "claude" and client is not None:
        router_model = settings.router_model or settings.answer_model
        router = ClaudeRouter(client, router_model)
    else:
        router = LocalRouter(embedder, settings.metric_similarity)
    answerer: Answerer
    if settings.answerer == "claude" and client is not None:
        answerer = ClaudeAnswerer(
            client, settings.answer_model, settings.answer_effort, settings.max_output_tokens
        )
    else:
        if reranker.model == _MINILM_RERANKER and "extractive_threshold" not in settings.model_fields_set:
            raise ConfigurationError(
                f"the extractive answerer with {_MINILM_RERANKER} needs an explicit "
                "ANSWERS_EXTRACTIVE_THRESHOLD override"
            )
        answerer = ExtractiveAnswerer(reranker, settings.extractive_threshold)
    return AnswerService(
        pool=pool,
        searcher=build_searcher(settings, pool, embedder.family, stack=stack),
        embedder=embedder,
        reranker=reranker,
        router=router,
        answerer=answerer,
        limits=Limits(pool, settings.requests_per_minute, settings.daily_spend_limit_usd, settings.business_tz),
        candidates=settings.candidates,
        context_chunks=settings.context_chunks,
        max_question_chars=settings.max_question_chars,
        rerank=settings.rerank_enabled,
    )


@contextmanager
def running_service(settings: Settings) -> Iterator[AnswerService]:
    with ExitStack() as stack:
        pool = stack.enter_context(open_pool(settings.database_url))
        yield build_service(settings, pool, stack=stack)
