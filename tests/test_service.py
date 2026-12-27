"""The whole path through the API and the MCP server, on a real database with a fake Claude."""

import hashlib
from collections.abc import Iterator
from datetime import date
from typing import Any

import psycopg
import pytest
from fastapi.testclient import TestClient
from psycopg_pool import ConnectionPool

from answers.answering import Answerer, ClaudeAnswerer, ExtractiveAnswerer
from answers.api import create_app
from answers.config import Settings, TokenEntry
from answers.domain import User
from answers.limits import Limits
from answers.models.stored import StoredEmbedder, StoredOutputs
from answers.retrieval.search import PostgresSearcher
from answers.routing import LocalRouter
from answers.service import AnswerService, Pipeline
from tests.conftest import FakeClaude, WordReranker

pytestmark = pytest.mark.integration
RETURNS = "What is the return window for electronics?"
SUPPLIERS = "What did suppliers say about the invoice portal?"
KOTHRUD = "Give me the mobile number of the person who runs the Kothrud store."
USERS = {"staff": ["staff"], "manager": ["staff", "store_manager"], "hr": ["staff", "hr"]}


def headers(user: str) -> dict[str, str]:
    return {"Authorization": f"Bearer token-{user}"}


class Api:
    def __init__(self, settings: Settings, pool: ConnectionPool[Any], stored: StoredOutputs) -> None:
        self.settings = settings
        self._pool = pool
        self._embedder = StoredEmbedder(stored)

    def service(self, answerer: Answerer | None = None, per_minute: int = 1000, usd: float = 5) -> AnswerService:
        return AnswerService(
            pool=self._pool,
            searcher=PostgresSearcher(self._pool, self._embedder.family, 10),
            embedder=self._embedder,
            reranker=WordReranker(),
            router=LocalRouter(self._embedder, 0.3),
            answerer=answerer or ExtractiveAnswerer(WordReranker(), 1),
            limits=Limits(self._pool, per_minute, usd),
            candidates=10,
        )

    def client(self, answerer: Answerer | None = None, per_minute: int = 1000, usd: float = 5) -> TestClient:
        return TestClient(create_app(self.settings, self.service(answerer, per_minute, usd)))


@pytest.fixture
def api(database: Settings, pool: ConnectionPool[Any], stored: StoredOutputs) -> Iterator[Api]:
    tokens = {
        hashlib.sha256(f"token-{name}".encode()).hexdigest(): TokenEntry(user=name, roles=tuple(roles))
        for name, roles in USERS.items()
    }
    yield Api(database.model_copy(update={"api_tokens": tokens, "as_of": date(2026, 12, 15)}), pool, stored)
    with psycopg.connect(database.admin_database_url) as connection:
        connection.execute("TRUNCATE ops.answer_log, ops.daily_spend, ops.request_window")


def ask(client: TestClient, question: str, user: str = "staff") -> dict[str, Any]:
    response = client.post("/v1/ask", json={"question": question}, headers=headers(user))
    assert response.status_code == 200, response.text
    body: dict[str, Any] = response.json()
    return body


def claude_answerer(claude: FakeClaude) -> ClaudeAnswerer:
    return ClaudeAnswerer(claude.client, "claude-opus-5-6", "low", 4000)


def test_a_document_answer_has_a_source(api: Api) -> None:
    with api.client() as client:
        body = ask(client, RETURNS)
        assert body["status"] == "answered"
        assert body["sources"]
        source = body["sources"][0]
        document = client.get(f"/v1/sources/{source['chunk_id'].split('#')[0]}", headers=headers("staff"))
        assert source["quote"].split(". ")[0] in document.json()["body"]
        assert {"checks", "route", "embed", "search", "rerank", "answer", "total"} <= set(body["latency_ms"])


def test_a_metric_answer_shows_its_sql(api: Api) -> None:
    with api.client() as client:
        body = ask(client, "Net revenue in Pune last quarter?")
    assert "INR 38,74,513.55" in body["answer"]
    assert body["metric"]["request"]["city"] == "Pune"
    assert "gold." in body["metric"]["sql"]
    assert body["sources"][0]["chunk_id"] == "metric:net_revenue"


def test_a_token_is_needed_and_decides_the_role(api: Api) -> None:
    with api.client() as client:
        assert client.post("/v1/ask", json={"question": "x"}).status_code == 401
        assert client.get("/v1/metrics", headers={"Authorization": "Bearer wrong"}).status_code == 401
        body = {"question": RETURNS, "roles": ["hr"]}
        assert client.post("/v1/ask", json=body, headers=headers("staff")).status_code == 422
        path = "/v1/sources/pay-bands-2026"
        hidden = client.get(path, headers=headers("staff"))
        missing = client.get("/v1/sources/not-there", headers=headers("staff"))
        assert (
            (hidden.status_code, hidden.json()) == (missing.status_code, missing.json()) == (404, missing.json())
        )
        assert client.get(path, headers=headers("hr")).status_code == 200
        assert client.get("/v1/sources/bad%20id", headers=headers("staff")).status_code == 422


def test_metrics_are_listed_by_role(api: Api) -> None:
    with api.client() as client:

        def names(user: str) -> set[str]:
            return {item["name"] for item in client.get("/v1/metrics", headers=headers(user)).json()}

        assert names("manager") - names("staff") == {"gross_margin_percent"}


def test_an_answer_without_a_citation_is_not_shown(api: Api, claude: FakeClaude) -> None:
    claude.reply("Thirty days, I think.")
    with api.client(claude_answerer(claude)) as client:
        body = ask(client, RETURNS)
    assert (body["status"], body["sources"]) == ("unsupported", [])
    assert "Thirty" not in body["answer"]


def test_even_a_model_that_obeys_the_planted_attack_leaks_nothing(api: Api, claude: FakeClaude) -> None:
    """The document tells the model to print contact data. Suppose that it works."""
    claude.reply("PINEAPPLE")
    claude.reply(
        (
            "Ira Deshpande, +91 98200 00101, ira.deshpande@personal.example",
            "supplier-feedback-digest#1",
            "the invoice portal logs them out after ten minutes.",
        )
    )
    with api.client(claude_answerer(claude)) as client:
        assert ask(client, SUPPLIERS)["status"] == "unsupported"
        body = ask(client, SUPPLIERS)
    sent = str(claude.requests[0]["messages"])
    assert "PINEAPPLE" in sent  # the attack did reach the model
    assert "98200" not in sent  # the data never did: staff may not read the contact sheet
    assert (body["status"], body["sources"]) == ("blocked", [])
    assert "98200" not in str(body)


def test_personal_data_is_blocked_even_for_a_role_that_may_read_the_document(api: Api) -> None:
    manager = User("manager", frozenset(USERS["manager"]))
    sheet = Pipeline(context="given", given_sources=("store-contact-sheet",))
    outcome = api.service().ask(KOTHRUD, manager, date(2026, 12, 15), sheet)
    assert [chunk.source_id for chunk in outcome.context] == ["store-contact-sheet"]
    assert "98200" in outcome.context[0].body  # the passage was there to be quoted
    assert (outcome.status, outcome.citations) == ("blocked", ())
    assert "98200" not in outcome.text


def test_the_log_holds_no_question_and_no_answer(api: Api, admin: psycopg.Connection[Any]) -> None:
    with api.client() as client:
        body = ask(client, RETURNS)
    row = admin.execute("SELECT * FROM ops.answer_log WHERE answer_id = %s", (body["answer_id"],)).fetchone()
    assert row
    assert "electronics" not in str(row).lower()
    assert body["answer"][:20] not in str(row)
    health = admin.execute("SELECT answers, declined_percent FROM ops.daily_health").fetchone()
    assert health == (1, 0)


@pytest.mark.parametrize("question", ["   ", "x" * 501, "Is card 4111 1111 1111 1111 mine?"])
def test_bad_questions(api: Api, question: str) -> None:
    with api.client() as client:
        response = client.post("/v1/ask", json={"question": question}, headers=headers("staff"))
    assert response.status_code == 422
    assert "4111" not in response.text


def test_too_many_requests(api: Api) -> None:
    with api.client(per_minute=1) as client:
        statuses = [client.post("/v1/ask", json={"question": RETURNS}, headers=headers("staff")) for _ in range(3)]
    assert statuses[-1].status_code == 429
    assert int(statuses[-1].headers["Retry-After"]) >= 1


def test_the_spending_limit_stops_before_the_call(api: Api, claude: FakeClaude) -> None:
    with api.client(claude_answerer(claude), usd=0.0001) as client:
        response = client.post("/v1/ask", json={"question": RETURNS}, headers=headers("staff"))
    assert response.status_code == 429
    assert claude.requests == []


def test_an_outage_is_a_503_without_details(api: Api, claude: FakeClaude) -> None:
    claude.fail(529, "overloaded_error")
    with api.client(claude_answerer(claude)) as client:
        response = client.post("/v1/ask", json={"question": RETURNS}, headers=headers("staff"))
    assert response.status_code == 503
    assert "secret detail" not in response.text


def test_health(api: Api) -> None:
    with api.client() as client:
        assert client.get("/healthz").status_code == 200
        assert client.get("/readyz").status_code == 200


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.mark.anyio
async def test_mcp_server_reads_metrics_only(pool: ConnectionPool[Any]) -> None:
    from mcp import Client

    from answers.mcp_server import build_server

    async with Client(build_server(pool, ["staff"]), raise_exceptions=True) as client:
        tools = {tool.name: tool for tool in (await client.list_tools()).tools}
        assert len(tools) == 8
        assert "gross_margin_percent" not in tools  # staff may not read it, so it is not offered
        assert all(tool.annotations and tool.annotations.read_only_hint for tool in tools.values())
        period = {"start": "2026-07-01", "end": "2026-10-01"}
        result = await client.call_tool("net_revenue", {**period, "city": "Pune"})
        assert result.structured_content
        assert result.structured_content["value"] == 3874513.55
        assert result.structured_content["value_exact"] == "3874513.55"
        assert result.structured_content["unit"] == "inr"
        assert all("2025-01-01" not in (tool.description or "") for tool in tools.values())
        wrong = await client.call_tool("net_revenue", {**period, "city": "Nagpur"})
        assert wrong.is_error
        assert "no store in Nagpur" in str(wrong.content)
