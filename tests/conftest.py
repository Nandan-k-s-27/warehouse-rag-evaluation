"""Shared fixtures. Integration tests use one Postgres container with the real corpus and stored embeddings."""

import json
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

import anthropic
import httpx2 as httpx
import psycopg
import pytest
from psycopg_pool import ConnectionPool

from answers import db
from answers.config import Settings
from answers.db import open_pool
from answers.ingest import ingest, load_documents
from answers.models.base import Scored
from answers.models.stored import StoredEmbedder, StoredOutputs
from gold.generate import GoldData, generate, load

ROOT = Path(__file__).parent.parent
Handler = Callable[[dict[str, Any]], tuple[int, dict[str, Any]]]


class FakeClaude:
    """The real SDK over a fake network, so that requests and replies go through the SDK's own code."""

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.headers: list[Any] = []
        self.replies: list[tuple[int, dict[str, Any]]] = []
        self.client = anthropic.Anthropic(
            api_key="test-key",
            max_retries=0,
            http_client=anthropic.DefaultHttpxClient(transport=httpx.MockTransport(self._handle)),
        )

    def _handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(json.loads(request.content))
        self.headers.append(request.headers)
        status, body = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        return httpx.Response(status, json=body, headers={"request-id": "req_test"})

    def reply(
        self,
        *texts: str | tuple[str, str] | tuple[str, str, str] | tuple[str, str, str, str],
        stop_reason: str = "end_turn",
        model: str = "claude-opus-5-6",
        iterations: list[dict[str, Any]] | None = None,
    ) -> None:
        """Queue a message. Tuples are (text, source[, cited_text[, title]])."""
        content: list[dict[str, Any]] = []
        for item in texts:
            source: str | None = None
            cited_text: str | None = None
            title = "A title"
            if isinstance(item, tuple):
                text = item[0]
                source = item[1]
                cited_text = item[2] if len(item) >= 3 else item[0]
                if len(item) == 4:
                    title = item[3]
            else:
                text = item
            block: dict[str, Any] = {"type": "text", "text": text}
            if source is not None:
                block["citations"] = [
                    {
                        "type": "search_result_location",
                        "cited_text": cited_text if cited_text is not None else text,
                        "source": source,
                        "title": title,
                        "search_result_index": 0,
                        "start_block_index": 0,
                        "end_block_index": 1,
                    }
                ]
            content.append(block)
        usage: dict[str, Any] = {"input_tokens": 1000, "output_tokens": 100}
        if iterations:
            usage["iterations"] = iterations
        message = {
            "id": "msg_test",
            "type": "message",
            "role": "assistant",
            "model": model,
            "content": content,
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "usage": usage,
        }
        self.replies.append((200, message))

    def fail(self, status: int, kind: str = "api_error") -> None:
        self.replies.append((status, {"type": "error", "error": {"type": kind, "message": "secret detail"}}))


@pytest.fixture
def claude() -> FakeClaude:
    return FakeClaude()


class WordReranker:
    """Counts shared words. Enough to test the plumbing without a model."""

    model = "word-overlap"

    def score(self, question: str, texts: Sequence[str]) -> Scored:
        words = set(question.lower().split())
        return Scored([float(len(words & set(text.lower().split()))) for text in texts], 1)


@pytest.fixture(scope="session")
def gold_data() -> GoldData:
    return generate()


@pytest.fixture(scope="session")
def stored() -> StoredOutputs:
    return StoredOutputs(ROOT / "evaluation/stored/model_outputs.npz")


@pytest.fixture(scope="session")
def database(gold_data: GoldData, stored: StoredOutputs) -> Iterator[Settings]:
    from testcontainers.community.postgres import PostgresContainer

    with PostgresContainer("pgvector/pgvector:pg18", driver=None, dbname="answers") as container:
        admin = container.get_connection_url()
        host, port = container.get_container_host_ip(), container.get_exposed_port(5432)
        settings = Settings(
            _env_file=None,
            admin_database_url=admin,
            database_url=f"postgresql://answers_app:test@{host}:{port}/answers",
            corpus_dir=ROOT / "corpus/documents",
            stored_scores=ROOT / "evaluation/stored/model_outputs.npz",
            embeddings="stored",
            reranker="stored",
        )
        db.migrate(admin, "test")
        with psycopg.connect(admin) as connection:
            load(connection, gold_data)
            ingest(connection, load_documents(settings.corpus_dir), StoredEmbedder(stored), settings.chunk_tokens)
        yield settings


@pytest.fixture
def admin(database: Settings) -> Iterator[psycopg.Connection[Any]]:
    """An owner connection. Whatever a test changes is rolled back."""
    with psycopg.connect(database.admin_database_url) as connection:
        yield connection
        connection.rollback()


@pytest.fixture
def pool(database: Settings) -> Iterator[ConnectionPool[psycopg.Connection[Any]]]:
    with open_pool(database.database_url) as opened:
        yield opened
