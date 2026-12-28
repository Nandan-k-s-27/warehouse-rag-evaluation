"""Regressions for the Azure backend, the command line and compose.yaml."""

import json
import os
import shutil
import subprocess
import types
from collections.abc import Iterator
from contextlib import nullcontext
from datetime import date
from pathlib import Path
from typing import Any

import psycopg
import pytest
from typer.testing import CliRunner

from answers import cli
from answers.config import Settings, get_settings
from answers.retrieval.azure import AzureSearcher, connect, publish
from answers.retrieval.search import SearchError
from tests.conftest import ROOT

TODAY = date(2026, 12, 15)


# --- B01: ingest and setup publish to Azure


def _fake_ingest(
    monkeypatch: pytest.MonkeyPatch, backend: str, events: list[str], error: Exception | None
) -> None:
    settings = Settings(_env_file=None, search_backend=backend)
    report = types.SimpleNamespace(documents=1, chunks=2, embedded=0, access_updated=1, deleted=0)

    def fake_publish(*_: Any) -> int:
        events.append("publish")
        if error:
            raise error
        return 2

    monkeypatch.setattr(cli, "_settings", lambda: settings)
    monkeypatch.setattr("answers.ingest.load_documents", lambda _: [])
    monkeypatch.setattr("answers.ingest.ingest", lambda *_: events.append("ingest") or report)  # type: ignore[func-returns-value]
    monkeypatch.setattr("answers.factory.build_embedder", lambda _: None)
    monkeypatch.setattr("answers.retrieval.azure.publish", fake_publish)
    monkeypatch.setattr(psycopg, "connect", lambda *_, **__: nullcontext())


@pytest.mark.parametrize(("backend", "expected"), [("azure", ["ingest", "publish"]), ("postgres", ["ingest"])])
def test_ingest_publishes_only_to_azure(
    monkeypatch: pytest.MonkeyPatch, backend: str, expected: list[str]
) -> None:
    events: list[str] = []
    _fake_ingest(monkeypatch, backend, events, None)
    result = CliRunner().invoke(cli.app, ["ingest"])
    assert result.exit_code == 0, result.output
    assert events == expected


@pytest.mark.parametrize("error", [SearchError("Azure is down"), psycopg.OperationalError("secret")])
def test_ingest_fails_clearly_when_publishing_fails(monkeypatch: pytest.MonkeyPatch, error: Exception) -> None:
    _fake_ingest(monkeypatch, "azure", [], error)
    result = CliRunner().invoke(cli.app, ["ingest"])
    assert result.exit_code == 1
    text = " ".join(result.output.split())
    assert "Publishing to Azure AI Search failed" in text
    assert "answers publish-azure" in text
    assert "secret" not in text


def test_setup_publishes_to_azure(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []
    _fake_ingest(monkeypatch, "azure", events, None)
    monkeypatch.setattr("answers.db.migrate", lambda *_: [])
    monkeypatch.setattr(cli, "_import_gold_load", lambda: lambda _: "gold")
    monkeypatch.setattr("answers.factory.build_reranker", lambda _: None)
    result = CliRunner().invoke(cli.app, ["setup"])
    assert result.exit_code == 0, result.output
    assert events == ["ingest", "publish"]


# --- B02: Azure SDK errors become SearchError


def _azure_error() -> Exception:
    exceptions = pytest.importorskip("azure.core.exceptions")
    error: Exception = exceptions.ServiceRequestError("https://secret.search.windows.net unreachable")
    return error


class _FailingClient:
    def __init__(self, error: Exception, *, lazy: bool) -> None:
        self.error = error
        self.lazy = lazy

    def search(self, **_: Any) -> Any:
        if not self.lazy:
            raise self.error

        def rows() -> Iterator[dict[str, Any]]:
            raise self.error
            yield {}

        return rows()


@pytest.mark.parametrize("lazy", [False, True])
def test_azure_errors_are_search_errors(lazy: bool) -> None:
    searcher = AzureSearcher(_FailingClient(_azure_error(), lazy=lazy), family="voyage-4")
    calls = (
        lambda: searcher.search("q", None, {"staff"}, TODAY, "words", 5),
        lambda: searcher.chunks_of(["a"], {"staff"}, TODAY),
        searcher.check,
    )
    for call in calls:
        with pytest.raises(SearchError, match="ServiceRequestError") as caught:
            call()
        assert "secret" not in str(caught.value)


def test_azure_publish_errors_are_search_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    error = _azure_error()
    indexes = pytest.importorskip("azure.search.documents.indexes")

    def fail(*_: Any, **__: Any) -> None:
        raise error

    monkeypatch.setattr(indexes.SearchIndexClient, "create_or_update_index", fail)
    row = ("a#1", "a", "T", "B", ["staff"], TODAY, None, "[0.1]", "voyage-4-lite")
    connection = types.SimpleNamespace(execute=lambda *_: types.SimpleNamespace(fetchall=lambda: [row]))
    settings = Settings(
        _env_file=None, azure_search_endpoint="https://example.search.windows.net", azure_search_api_key="k"
    )
    with pytest.raises(SearchError, match="ServiceRequestError"):
        publish(connection, settings)  # type: ignore[arg-type]


# --- B04: timeouts and retries


def test_azure_client_has_timeouts(monkeypatch: pytest.MonkeyPatch) -> None:
    documents = pytest.importorskip("azure.search.documents")
    seen: dict[str, Any] = {}
    monkeypatch.setattr(documents, "SearchClient", lambda *_, **kwargs: seen.update(kwargs))
    connect(
        Settings(
            _env_file=None, azure_search_endpoint="https://example.search.windows.net", azure_search_api_key="k"
        )
    )
    assert seen == {"connection_timeout": 5, "read_timeout": 10, "retry_total": 2, "retry_status": 0}


# --- B22: invalid settings name the setting, never the value


@pytest.fixture
def clean_settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[pytest.MonkeyPatch]:
    monkeypatch.chdir(tmp_path)  # no .env
    get_settings.cache_clear()
    yield monkeypatch
    get_settings.cache_clear()


@pytest.mark.parametrize(
    ("name", "value", "location"),
    [
        ("ANSWERS_SEARCH_DEPTH", "sekret", "search_depth"),
        ("ANSWERS_BUSINESS_TZ", "sekret/zone", "business_tz"),
        ("ANSWERS_API_TOKENS", '{"sekret-token": {"user": "", "roles": ["staff"]}}', "api_tokens"),
        ("ANSWERS_API_TOKENS", "sekret not json", "api_tokens"),
    ],
)
def test_invalid_settings_are_named_without_their_value(
    clean_settings: pytest.MonkeyPatch, name: str, value: str, location: str
) -> None:
    clean_settings.setenv(name, value)
    result = CliRunner().invoke(cli.app, ["health"])
    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)
    assert "Invalid settings" in result.output
    assert location in result.output
    assert "sekret" not in result.output


# --- B07: compose.yaml passes the settings of .env through


def _compose_environment(tmp_path: Path, env_file: str) -> dict[str, dict[str, str]]:
    docker = shutil.which("docker")
    if docker is None:
        pytest.skip("docker is not installed")
    path = tmp_path / "test.env"
    path.write_text(env_file, encoding="utf-8")
    environment = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith(("ANSWERS_", "ANTHROPIC_", "COMPOSE_")) and not name.endswith("_PASSWORD")
    }
    command = [docker, "compose", "--env-file", str(path), "-f", str(ROOT / "compose.yaml")]
    command += ["config", "--format", "json"]
    done = subprocess.run(command, capture_output=True, text=True, env=environment, check=False, timeout=60)
    if "is not a docker command" in done.stderr:
        pytest.skip("docker compose is not installed")
    assert done.returncode == 0, done.stderr
    services = json.loads(done.stdout)["services"]
    return {
        name: {key: value for key, value in services[name]["environment"].items() if value is not None}
        for name in ("setup", "api")
    }


def _settings_from(monkeypatch: pytest.MonkeyPatch, environment: dict[str, str]) -> Settings:
    for name in list(os.environ):
        if name.startswith("ANSWERS_"):
            monkeypatch.delenv(name)
    for name, value in environment.items():
        monkeypatch.setenv(name, value)
    return Settings(_env_file=None)


def _example_names() -> list[str]:
    lines = (ROOT / ".env.example").read_text(encoding="utf-8").splitlines()
    return [line[2:].split("=")[0] for line in lines if line.startswith("# ANSWERS_")]


@pytest.mark.parametrize("empty", [False, True])
def test_compose_defaults_are_those_of_the_app(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, empty: bool
) -> None:
    # Passed on only when set. The threshold too: the app asks whether it was chosen on purpose.
    optional = {"ANSWERS_ROUTER_MODEL", "ANSWERS_VOYAGE_API_KEY", "ANSWERS_AZURE_SEARCH_API_KEY"}
    optional |= {"ANSWERS_AZURE_SEARCH_ENDPOINT", "ANSWERS_EXTRACTIVE_THRESHOLD"}
    lines = "".join(f"{name}=\n" for name in _example_names() if name not in optional) if empty else ""
    services = _compose_environment(tmp_path, lines)
    plain = _settings_from(monkeypatch, {})
    for environment in services.values():
        assert not optional & environment.keys()
        settings = _settings_from(monkeypatch, environment)
        ignored = {"database_url", "admin_database_url", "as_of", "api_tokens"}
        assert settings.model_dump(exclude=ignored) == plain.model_dump(exclude=ignored)
        assert settings.as_of == TODAY
        assert sorted(entry.user for entry in settings.api_tokens.values()) == [
            "finance",
            "manager",
            "people-team",
            "staff",
        ]


def test_compose_passes_every_setting_of_the_example(tmp_path: Path) -> None:
    # Paths and database addresses belong to the containers and are not taken from .env.
    fixed = {
        f"ANSWERS_{name}"
        for name in ("DATABASE_URL", "ADMIN_DATABASE_URL", "APP_PASSWORD", "CORPUS_DIR", "MODEL_DIR")
    } | {"ANSWERS_STORED_SCORES"}
    names = [name for name in _example_names() if name not in fixed]
    lines = "".join(f"{name}=x-{index}\n" for index, name in enumerate(names))
    lines += "ANSWERS_DATABASE_URL=postgresql://localhost/x\nANSWERS_MODEL_DIR=elsewhere\n"
    services = _compose_environment(tmp_path, lines)
    for environment in services.values():
        assert {name: environment.get(name) for name in names} == {
            name: f"x-{index}" for index, name in enumerate(names)
        }
        assert "@db:5432" in environment["ANSWERS_DATABASE_URL"]
        assert "ANSWERS_MODEL_DIR" not in environment
    assert "ANSWERS_ADMIN_DATABASE_URL" not in services["api"]


def test_compose_demo_tokens_can_be_replaced(tmp_path: Path) -> None:
    tokens = '{"' + "a" * 64 + '": {"user": "me", "roles": ["staff"]}}'
    for value in (tokens, "{}"):
        services = _compose_environment(tmp_path, f"ANSWERS_API_TOKENS='{value}'\n")
        assert services["api"]["ANSWERS_API_TOKENS"] == value


def test_a_busy_service_does_not_make_the_caller_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    documents = pytest.importorskip("azure.search.documents")
    requests = pytest.importorskip("requests")
    calls: list[str] = []
    sleeps: list[float] = []

    def busy(_: Any, method: str, url: str, **__: Any) -> Any:
        calls.append(method)
        response = requests.Response()
        response.status_code = 503
        response.headers.update({"Retry-After": "30", "Content-Type": "application/json"})
        response._content = b"{}"
        response._content_consumed = True
        response.raw = types.SimpleNamespace(enforce_content_length=False, close=lambda: None)
        response.url = url
        return response

    monkeypatch.setattr(requests.Session, "request", busy)  # no network
    monkeypatch.setattr("time.sleep", sleeps.append)
    assert documents.SearchClient  # the real client, with the real retry policy
    client = connect(
        Settings(
            _env_file=None, azure_search_endpoint="https://example.search.windows.net", azure_search_api_key="k"
        )
    )
    searcher = AzureSearcher(client)
    for call in (lambda: searcher.search("q", None, {"staff"}, TODAY, "words", 5), searcher.check):
        with pytest.raises(SearchError, match="HTTP 503"):
            call()
    assert (len(calls), sleeps) == (2, [])
