"""Regressions for the API, the logs and the settings."""

import hashlib
import json
import logging
import threading
import types
from contextlib import ExitStack, nullcontext
from pathlib import Path
from typing import Any

import psycopg
import pytest
import structlog
from anyio import to_thread
from fastapi.testclient import TestClient
from pydantic import ValidationError
from structlog.testing import capture_logs

from answers import api, db, logs
from answers.claude import ClaudeError
from answers.config import Settings, TokenEntry
from answers.retrieval.search import SearchError

TOKEN = "test-token"
TOKEN_HASH = hashlib.sha256(TOKEN.encode()).hexdigest()
AUTH = {"Authorization": f"Bearer {TOKEN}"}
JSON_AUTH = {**AUTH, "Content-Type": "application/json"}


def _config(**values: Any) -> Settings:
    tokens = {TOKEN_HASH: TokenEntry(user="alice", roles=("staff",))}
    return Settings(_env_file=None, api_tokens=tokens, **values)


class _Service:
    def __init__(self, error: Exception | None = None, **attributes: Any) -> None:
        self.error = error
        self.__dict__.update(attributes)

    def ask(self, *_: Any) -> Any:
        assert self.error is not None
        raise self.error


def _client(service: Any) -> TestClient:
    return TestClient(api.create_app(_config(), service), raise_server_exceptions=False)


# --- A15: input that cannot be echoed


@pytest.mark.parametrize(
    "body",
    [
        rb'{"question": "sekret \ud800"}',
        b'{"question": NaN}',
        b'{"question": Infinity}',
        b'{"question": "hi", "sekret": -Infinity}',
        rb'{"question": "hi", "sekret \ud800": 1}',
        b'{"question": sekret',
    ],
)
def test_unrepresentable_input_is_a_422_that_echoes_nothing(body: bytes) -> None:
    with _client(_Service()) as client:
        response = client.post("/v1/ask", content=body, headers=JSON_AUTH)
    assert response.status_code == 422
    assert "sekret" not in response.text
    for item in response.json()["detail"]:
        assert set(item) == {"type", "msg", "loc"}
        assert item["loc"][0] == "body"


def test_validation_errors_still_name_the_field() -> None:
    with _client(_Service()) as client:
        response = client.post("/v1/ask", json={"question": ""}, headers=AUTH)
    assert response.json()["detail"][0]["loc"] == ["body", "question"]


# --- B05: a burst must not stall the service


def test_busy_service_refuses_more_and_stays_healthy(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(api, "MAX_IN_FLIGHT_ASKS", 2, raising=False)
    release = threading.Event()
    entered = threading.Semaphore(0)

    class Slow(_Service):
        def ask(self, *_: Any) -> Any:
            entered.release()
            release.wait(10)
            raise SearchError("done")

    codes: list[int] = []
    threads: list[threading.Thread] = []

    def threads_allowed(client: TestClient, count: int) -> None:
        assert client.portal is not None
        client.portal.call(lambda: setattr(to_thread.current_default_thread_limiter(), "total_tokens", count))

    with _client(Slow()) as client:

        def call(method: str, path: str, **options: Any) -> None:
            codes.append(client.request(method, path, **options).status_code)

        def start(method: str, path: str, **options: Any) -> threading.Thread:
            thread = threading.Thread(target=call, args=(method, path), kwargs=options)
            thread.start()
            threads.append(thread)
            return thread

        ask: dict[str, Any] = {"json": {"question": "hi"}, "headers": AUTH}
        try:
            for _ in range(2):
                start("POST", "/v1/ask", **ask)
            assert entered.acquire(timeout=5)
            assert entered.acquire(timeout=5)
            threads_allowed(client, 2)  # no thread is free: neither a refusal nor health may need one
            third = start("POST", "/v1/ask", **ask)
            third.join(5)
            assert codes == [503]
            health = start("GET", "/healthz")
            health.join(5)
            assert codes == [503, 200]
        finally:
            threads_allowed(client, 40)  # first, so that a failure cannot leave a request waiting
            release.set()
            for thread in threads:
                thread.join(10)
        for _ in range(3):  # the slots are given back, also after an error
            call("POST", "/v1/ask", **ask)
            assert entered.acquire(timeout=1)


def test_busy_response_says_when_to_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(api, "MAX_IN_FLIGHT_ASKS", 0, raising=False)
    with _client(_Service(AssertionError("not reached"))) as client:
        response = client.post("/v1/ask", json={"question": "hi"}, headers=AUTH)
    assert response.status_code == 503
    assert int(response.headers["retry-after"]) > 0


# --- B11: enough to find the fault, nothing that was typed


@pytest.mark.parametrize(
    ("error", "event", "message"),
    [
        (RuntimeError("sekret"), "unhandled_error", None),
        (psycopg.OperationalError("sekret"), "backend_failed", None),
        (SearchError("the index is empty"), "backend_failed", "the index is empty"),
    ],
)
def test_errors_are_logged_with_their_stack(error: Exception, event: str, message: str | None) -> None:
    with _client(_Service(error)) as client, capture_logs() as entries:
        client.post("/v1/ask", json={"question": "hi"}, headers=AUTH)
    entry = next(item for item in entries if item["event"] == event)
    assert entry["kind"] == type(error).__name__
    assert any("test_api_ops_regressions.py" in frame and "in ask" in frame for frame in entry["stack"])
    assert entry.get("message") == message
    assert "sekret" not in repr(entries)


# --- B15: readiness


@pytest.mark.parametrize("backend", ["postgres", "azure"])
def test_not_ready_when_the_searcher_refuses(backend: str) -> None:
    def check() -> None:
        raise SearchError("foreign embedding family")

    row = types.SimpleNamespace(fetchone=lambda: (1,))
    connection = types.SimpleNamespace(execute=lambda *_: row)
    pool = types.SimpleNamespace(connection=lambda **_: nullcontext(connection))
    service = _Service(_pool=pool, _searcher=types.SimpleNamespace(check=check))
    app = api.create_app(_config(search_backend=backend), service)  # type: ignore[arg-type]
    with TestClient(app) as client:
        assert client.get("/readyz").status_code == 503


# --- B21: one JSON object per line, also from the libraries


def test_stdlib_logs_are_json(capsys: pytest.CaptureFixture[str]) -> None:
    logs.configure("INFO")
    structlog.contextvars.bind_contextvars(request_id="r-1")
    try:
        logging.getLogger("uvicorn.error").info("started %s", "now")
        try:
            raise RuntimeError("sekret")
        except RuntimeError:
            logging.getLogger("uvicorn.error").exception("Exception in ASGI application")
    finally:
        structlog.contextvars.clear_contextvars()
    text = capsys.readouterr().err
    first, second = [json.loads(line) for line in text.splitlines()]
    assert first["event"] == "started now"
    assert first["level"] == "info"
    assert first["request_id"] == "r-1"
    assert first["timestamp"]
    assert second["kind"] == "RuntimeError"
    assert second["stack"]
    assert "sekret" not in text


def test_configuring_twice_does_not_repeat_lines(capsys: pytest.CaptureFixture[str]) -> None:
    logs.configure("INFO")
    logs.configure("INFO")
    logging.getLogger("uvicorn.error").info("once")
    assert len(capsys.readouterr().err.splitlines()) == 1


# --- B24: clients are closed with the application


def test_lifespan_closes_the_clients(monkeypatch: pytest.MonkeyPatch) -> None:
    closed: list[str] = []

    def build(_: Settings, __: Any, stack: ExitStack | None = None) -> Any:
        assert stack is not None
        stack.callback(closed.append, "client")
        return _Service(ClaudeError("x"))

    monkeypatch.setattr(api, "open_pool", lambda *_: nullcontext(object()))
    monkeypatch.setattr(api, "build_service", build)
    with TestClient(api.create_app(_config())):
        assert closed == []
    assert closed == ["client"]


# --- N1: invalid settings never repeat what was typed


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("ANSWERS_SEARCH_DEPTH", "sekret"),
        ("ANSWERS_BUSINESS_TZ", "sekret/zone"),
        ("ANSWERS_MCP_ROLES", '["SEKRET-sekret"]'),
        ("ANSWERS_API_TOKENS", '{"sekret": {"user": "a", "roles": ["staff"]}}'),
        ("ANSWERS_API_TOKENS", '{"sekret": {"user": "", "roles": ["staff"]}}'),
        ("ANSWERS_API_TOKENS", '{"' + "a" * 64 + '": {"user": "a", "roles": ["SEKRET-sekret"]}}'),
        ("ANSWERS_API_TOKENS", '{"' + "a" * 64 + '": {"user": "a", "token": "sekret"}}'),
        ("ANSWERS_API_TOKENS", '{"' + "a" * 64 + '": "sekret"}'),
    ],
)
def test_invalid_settings_do_not_repeat_their_value(
    monkeypatch: pytest.MonkeyPatch, name: str, value: str
) -> None:
    monkeypatch.setenv(name, value)
    with pytest.raises(ValidationError) as caught:
        Settings(_env_file=None)
    assert "sekret" not in str(caught.value).lower()


@pytest.mark.parametrize("source", ["environment", "file"])
def test_empty_values_are_as_if_unset(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, source: str) -> None:
    names = ("ANSWERS_EXTRACTIVE_THRESHOLD", "ANSWERS_AZURE_SEARCH_ENDPOINT", "ANSWERS_AZURE_SEARCH_API_KEY")
    for name in names:
        monkeypatch.delenv(name, raising=False)
    env_file = None
    if source == "environment":
        for name in names:
            monkeypatch.setenv(name, "")
    else:
        env_file = tmp_path / ".env"
        env_file.write_text("".join(f"{name}=\n" for name in names), encoding="utf-8")
    settings = Settings(_env_file=env_file)
    assert settings.azure_search_endpoint is None
    assert "extractive_threshold" not in settings.model_fields_set


def test_unknown_names_in_a_token_entry_are_not_repeated(monkeypatch: pytest.MonkeyPatch) -> None:
    entry = {"user": "a", "roles": ["staff"], "sekret": 1}
    monkeypatch.setenv("ANSWERS_API_TOKENS", json.dumps({"a" * 64: entry}))
    with pytest.raises(ValidationError) as caught:
        Settings(_env_file=None)
    assert "sekret" not in str(caught.value)
    assert "sekret" not in repr(caught.value.errors(include_input=False, include_context=False))
    assert "api_tokens" in str(caught.value)


def test_an_empty_app_password_is_still_refused_by_migrate(monkeypatch: pytest.MonkeyPatch) -> None:
    def connect(*_: Any, **__: Any) -> Any:
        raise AssertionError("migrate must refuse before it connects")

    monkeypatch.setenv("ANSWERS_APP_PASSWORD", "")
    monkeypatch.setattr(psycopg, "connect", connect)
    password = Settings(_env_file=None).app_password.get_secret_value()
    with pytest.raises(ValueError, match="app_password must not be empty"):
        db.migrate("postgresql://localhost/x", password)
