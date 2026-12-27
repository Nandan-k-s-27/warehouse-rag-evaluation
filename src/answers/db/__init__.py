"""Connections, migrations and the rights of the application role."""

import hashlib
from importlib.resources import files
from typing import Any

import psycopg
import structlog
from psycopg import sql
from psycopg_pool import ConnectionPool

log = structlog.get_logger()
# Arbitrary stable 64-bit PostgreSQL advisory lock key serializing concurrent migrate() runs.
# Held on a non-pooled connection, so PostgreSQL releases it automatically when the connection closes.
MIGRATION_LOCK = 7_262_118


def open_pool(
    url: str,
    max_size: int = 8,
    *,
    min_size: int = 1,
    timeout: float = 10.0,
    default_read_only: bool = False,
    prepare_threshold: int | None = None,
) -> ConnectionPool[psycopg.Connection[Any]]:
    """A pool for the app. A slow query is stopped after ten seconds."""
    options = "-c statement_timeout=10000 -c application_name=answers"
    if default_read_only:
        options += " -c default_transaction_read_only=on"
    return ConnectionPool(
        url,
        min_size=min_size,
        max_size=max_size,
        timeout=timeout,
        kwargs={"options": options, "prepare_threshold": prepare_threshold},
        check=ConnectionPool.check_connection,
        open=True,
    )


def migrate(url: str, app_password: str) -> list[str]:
    """Apply the migrations that are new. Safe to run from several places at once."""
    if not app_password:
        raise ValueError("app_password must not be empty")
    applied: list[str] = []
    with psycopg.connect(url, autocommit=True) as connection:
        connection.execute("SELECT pg_advisory_lock(%s)", (MIGRATION_LOCK,))
        connection.execute(
            "CREATE TABLE IF NOT EXISTS public.schema_migration "
            "(name text PRIMARY KEY, applied_at timestamptz NOT NULL DEFAULT now())"
        )
        connection.execute("ALTER TABLE public.schema_migration ADD COLUMN IF NOT EXISTS checksum text")
        done = {row[0]: row[1] for row in connection.execute("SELECT name, checksum FROM public.schema_migration")}
        folder = files(__package__) / "migrations"
        for file in sorted(folder.iterdir(), key=lambda item: item.name):
            if not file.name.endswith(".sql"):
                continue
            text = file.read_text(encoding="utf-8")
            checksum = hashlib.sha256(text.encode("utf-8")).hexdigest()
            if file.name in done:
                recorded = done[file.name]
                if recorded is None:
                    connection.execute(
                        "UPDATE public.schema_migration SET checksum = %s WHERE name = %s",
                        (checksum, file.name),
                    )
                elif recorded != checksum:
                    raise RuntimeError(f"migration {file.name} changed after it was applied")
                continue
            with connection.transaction():
                connection.execute(text.encode())
                connection.execute(
                    "INSERT INTO public.schema_migration (name, checksum) VALUES (%s, %s)",
                    (file.name, checksum),
                )
            applied.append(file.name)
            log.info("migration_applied", name=file.name)
        _grant(connection, app_password)
    return applied


def _grant(connection: psycopg.Connection[Any], app_password: str) -> None:
    """The app reads the Gold tables and the chunks, and writes only to its own log and limit tables."""
    role_exists = connection.execute("SELECT 1 FROM pg_roles WHERE rolname = 'answers_app'").fetchone() is not None
    verb = sql.SQL("ALTER" if role_exists else "CREATE")
    # Note: PostgreSQL logs DDL password literals when log_statement = 'ddl' or 'all'.
    connection.execute(
        sql.SQL("{} ROLE answers_app LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE PASSWORD {}").format(
            verb, sql.Literal(app_password)
        )
    )
    connection.execute(
        """
        CREATE SCHEMA IF NOT EXISTS gold;
        GRANT USAGE ON SCHEMA rag, gold, ops TO answers_app;
        GRANT SELECT ON ALL TABLES IN SCHEMA rag, gold TO answers_app;
        ALTER DEFAULT PRIVILEGES IN SCHEMA rag, gold GRANT SELECT ON TABLES TO answers_app;
        GRANT SELECT, INSERT ON ops.answer_log TO answers_app;
        GRANT SELECT, INSERT, UPDATE ON ops.daily_spend TO answers_app;
        GRANT SELECT, INSERT, UPDATE, DELETE ON ops.request_window TO answers_app;
        GRANT SELECT ON ops.daily_health TO answers_app;
        """
    )
