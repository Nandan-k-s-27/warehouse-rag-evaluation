"""Command line: prepare the database, load the data, ask a question, start the servers."""

import re
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Any

import psycopg
import typer
from psycopg_pool import PoolTimeout
from pydantic import ValidationError
from pydantic_settings import SettingsError
from rich.console import Console

from answers import logs
from answers.config import Settings, get_settings
from answers.domain import User

app = typer.Typer(no_args_is_help=True, pretty_exceptions_show_locals=False, help=__doc__)
console = Console()
ROLE_PATTERN = re.compile(r"^[a-z][a-z_]*$")


def _settings() -> Settings:
    try:
        settings = get_settings()
    except ValidationError as error:
        console.print("Invalid settings:", style="red", markup=False)
        for line in _describe(error):
            console.print(f"  {line}", style="red", markup=False, highlight=False, soft_wrap=True)
        raise typer.Exit(1) from error
    except SettingsError as error:  # a list or a table that is not JSON; the text names the field only
        console.print(f"Invalid settings: {error}", style="red", markup=False, soft_wrap=True)
        raise typer.Exit(1) from error
    logs.configure(settings.log_level)
    return settings


def _describe(error: ValidationError) -> list[str]:
    """Where and why, never what was typed: a setting can hold a key or a token."""
    lines = []
    for item in error.errors(include_url=False, include_input=False, include_context=False):
        location = [str(part) for part in item["loc"]]
        if location[:1] == ["api_tokens"] and len(location) > 1:
            location[1] = "*"  # the key of the table; someone may have typed the token itself there
        message = item["msg"]
        if item["type"] == "value_error":  # our own validators end with the value in quotes
            message = re.sub(r": ['\"].*", "", message, flags=re.DOTALL)
        lines.append(f"{'.'.join(location) or 'settings'}: {message}")
    return lines


def _validate_roles(roles: list[str]) -> None:
    if not roles or not all(ROLE_PATTERN.fullmatch(item) for item in roles):
        console.print("Each role must match ^[a-z][a-z_]*$.", style="red", markup=False)
        raise typer.Exit(1)


def _import_gold_load() -> Callable[[psycopg.Connection[Any]], Any]:
    try:
        from gold.generate import load
    except ModuleNotFoundError as error:
        if error.name not in {"gold", "gold.generate"}:
            raise
        repo_root = Path(__file__).resolve().parents[2]
        if not (repo_root / "gold" / "generate.py").is_file():
            console.print(
                "Cannot find the 'gold' package. Run from a source checkout where 'gold/' is present.",
                style="red",
                markup=False,
            )
            raise typer.Exit(1) from None
        if str(repo_root) not in sys.path:
            sys.path.insert(0, str(repo_root))
        from gold.generate import load
    return load


@app.command()
def migrate() -> None:
    """Create the tables and the application role."""
    from answers import db

    settings = _settings()
    try:
        applied = db.migrate(settings.admin_database_url, settings.app_password.get_secret_value())
    except psycopg.Error as error:
        console.print(f"Database error: {type(error).__name__}", style="red", markup=False)
        raise typer.Exit(1) from error
    console.print(f"{len(applied)} new migrations")


@app.command()
def load_gold() -> None:
    """Generate the Gold tables. Always the same rows."""
    load = _import_gold_load()
    settings = _settings()
    try:
        with psycopg.connect(settings.admin_database_url) as connection:
            console.print(load(connection), markup=False)
    except psycopg.Error as error:
        console.print(f"Database error: {type(error).__name__}", style="red", markup=False)
        raise typer.Exit(1) from error


@app.command()
def ingest() -> None:
    """Bring the index in line with the documents. Only changed text is embedded."""
    from answers.factory import build_embedder
    from answers.ingest import DocumentError, load_documents
    from answers.ingest import ingest as run
    from answers.models.base import ModelError

    settings = _settings()
    try:
        documents = load_documents(settings.corpus_dir)
        with psycopg.connect(settings.admin_database_url) as connection:
            report = run(connection, documents, build_embedder(settings), settings.chunk_tokens)
    except (DocumentError, ModelError) as error:
        console.print(str(error), style="red", markup=False)
        raise typer.Exit(1) from error
    except psycopg.Error as error:
        console.print(f"Database error: {type(error).__name__}", style="red", markup=False)
        raise typer.Exit(1) from error
    console.print(
        f"{report.documents} documents, {report.chunks} chunks: {report.embedded} embedded, "
        f"{report.access_updated} access changes, {report.deleted} deleted"
    )
    if settings.search_backend == "azure":
        # Without this, Azure keeps serving withdrawn documents and old access rules.
        _publish(settings, "Publishing to Azure AI Search failed; it may still serve old or withdrawn documents. ")


@app.command()
def publish_azure() -> None:
    """Copy the chunks and their vectors to Azure AI Search."""
    _publish(_settings())


def _publish(settings: Settings, failure: str = "") -> None:
    from answers.retrieval.azure import publish
    from answers.retrieval.search import SearchError

    advice = " Fix the cause and run `answers publish-azure`." if failure else ""
    try:
        with psycopg.connect(settings.admin_database_url) as connection:
            console.print(f"{publish(connection, settings)} chunks published")
    except SearchError as error:
        console.print(f"{failure}{error}.{advice}" if failure else str(error), style="red", markup=False)
        raise typer.Exit(1) from error
    except psycopg.Error as error:
        console.print(f"{failure}Database error: {type(error).__name__}.{advice}", style="red", markup=False)
        raise typer.Exit(1) from error


@app.command()
def setup() -> None:
    """Migrate, load the Gold tables, ingest, and download the models. Safe to repeat."""
    from answers.factory import build_reranker

    migrate()
    load_gold()
    ingest()
    build_reranker(_settings())  # so that the API does not start with a long download


@app.command()
def ask(
    question: str,
    role: Annotated[list[str] | None, typer.Option(help="Repeat for more than one role.")] = None,
) -> None:
    """Ask one question."""
    from answers.claude import ClaudeError
    from answers.factory import ConfigurationError, running_service
    from answers.guards import InputRejected
    from answers.limits import LimitReached
    from answers.models.base import ModelError
    from answers.retrieval.search import SearchError

    settings = _settings()
    roles = role or ["staff"]
    _validate_roles(roles)
    user = User("cli", frozenset(roles))
    try:
        with running_service(settings) as service:
            outcome = service.ask(question, user, settings.today())
    except (ClaudeError, ConfigurationError, InputRejected, LimitReached, ModelError, SearchError) as error:
        console.print(str(error), style="red", markup=False)
        raise typer.Exit(1) from error
    except (psycopg.Error, PoolTimeout) as error:
        console.print(f"Database error: {type(error).__name__}", style="red", markup=False)
        raise typer.Exit(1) from error
    console.print(outcome.text, highlight=False, markup=False)
    for citation in outcome.citations:
        console.print(f"  [{citation.chunk_id}] {citation.title}", style="dim", markup=False)
        if citation.quote:
            console.print(f"    {citation.quote}", style="dim", markup=False)
    if outcome.metric is not None and outcome.metric.sql:
        console.print(f"  SQL: {outcome.metric.sql}", style="dim", markup=False)
    total_ms = outcome.latency_ms.get("total")
    latency_text = f"{total_ms:.0f} ms" if isinstance(total_ms, int | float) else "n/a"
    console.print(
        f"{outcome.status} | {outcome.model} | USD {outcome.cost_usd:.4f} | {latency_text}",
        style="dim",
        markup=False,
    )


@app.command()
def health(
    days: Annotated[int, typer.Option(min=1, help="Number of days to show.")] = 7,
) -> None:
    """Declined answers, latency and cost by day."""
    from rich.table import Table

    settings = _settings()
    try:
        with psycopg.connect(settings.database_url) as connection:
            cursor = connection.execute(
                """
                SELECT day, answers, declined_percent, unsupported_percent, blocked_percent,
                       fallback_percent, p50_ms, p95_ms, cost_usd, error_percent
                FROM ops.daily_health
                ORDER BY day DESC
                LIMIT %s
                """,
                (days,),
            )
            names = [column.name for column in cursor.description or []]
            rows = cursor.fetchall()
    except (psycopg.Error, PoolTimeout) as error:
        console.print(f"Database error: {type(error).__name__}", style="red", markup=False)
        raise typer.Exit(1) from error
    if not rows:
        console.print("No questions have been answered yet.")
        return
    table = Table("", *[str(row[0]) for row in rows])
    for position, name in enumerate(names[1:], 1):
        table.add_row(name, *[str(row[position]) for row in rows])
    console.print(table)


@app.command()
def token(user: str, role: Annotated[list[str], typer.Option(help="Repeat for more than one role.")]) -> None:
    """Create an API token. Only its hash goes into the settings."""
    import hashlib
    import json
    import secrets

    clean_user = user.strip()
    if not clean_user:
        console.print("User must not be empty.", style="red", markup=False)
        raise typer.Exit(1)
    _validate_roles(role)
    value = secrets.token_urlsafe(32)
    entry = {hashlib.sha256(value.encode()).hexdigest(): {"user": clean_user, "roles": role}}
    console.print(f"Token, shown once: {value}", soft_wrap=True, highlight=False, markup=False)
    console.print(f"Add to ANSWERS_API_TOKENS: {json.dumps(entry)}", soft_wrap=True, highlight=False, markup=False)


@app.command()
def mcp() -> None:
    """Start the MCP server on standard input and output."""
    from answers.mcp_server import main

    main()


@app.command()
def serve(host: str = "127.0.0.1", port: int = 8000) -> None:
    """Start the API."""
    import uvicorn

    uvicorn.run("answers.api:create_app", factory=True, host=host, port=port, log_config=None)


if __name__ == "__main__":
    app()
