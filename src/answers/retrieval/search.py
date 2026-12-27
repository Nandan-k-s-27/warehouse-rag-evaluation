"""Search in Postgres. Another backend only has to provide the same `search` method."""

import math
from collections.abc import Collection, Sequence
from datetime import date
from importlib.resources import files
from typing import Any, Protocol

import psycopg
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from answers.domain import Chunk, Hit, Mode
from answers.ingest.pipeline import vector_literal
from answers.models.base import family_of

HYBRID_SQL = (files(__package__) / "hybrid.sql").read_text(encoding="utf-8")


class SearchError(Exception):
    """The index cannot be searched with the current settings."""


def chunk_sort_key(chunk: Chunk) -> tuple[str, int, int, str]:
    """Sort chunks by source prefix, then numerically by trailing `#<int>` suffix."""
    prefix, sep, suffix = chunk.chunk_id.rpartition("#")
    if sep and suffix.isascii() and suffix.isdigit():
        return (prefix, 0, int(suffix), "")
    return (chunk.chunk_id, 1, 0, chunk.chunk_id)


class Searcher(Protocol):
    def search(
        self,
        question: str,
        vector: Sequence[float] | None,
        roles: Collection[str],
        as_of: date,
        mode: Mode,
        limit: int,
    ) -> list[Hit]: ...

    def chunks_of(self, source_ids: Collection[str], roles: Collection[str], as_of: date) -> list[Chunk]: ...


# With a filter, one pass over the index can return too few rows, so it keeps scanning. With ef_search at 100 the
# index missed 3% of the ten nearest of 2,300 chunks. At 200 it found all of them in the same time.
INDEX_SETTINGS = "SET LOCAL hnsw.iterative_scan = strict_order; SET LOCAL hnsw.ef_search = 200"


class PostgresSearcher:
    def __init__(self, pool: ConnectionPool[psycopg.Connection[Any]], family: str, depth: int) -> None:
        self._pool = pool
        self._family = family
        self._depth = depth

    def search(
        self,
        question: str,
        vector: Sequence[float] | None,
        roles: Collection[str],
        as_of: date,
        mode: Mode,
        limit: int,
    ) -> list[Hit]:
        if mode != "words" and vector is None:
            raise ValueError(f"mode {mode} needs a vector")
        if vector is not None and not all(math.isfinite(value) for value in vector):
            raise ValueError("query vector contains non-finite values")
        if not roles:
            return []
        parameters = {
            "question": question,
            "query_vector": vector_literal(vector) if vector is not None else None,
            "roles": sorted(roles),
            "as_of": as_of,
            "use_words": mode != "vectors",
            "use_vectors": mode != "words",
            "depth": self._depth if mode == "hybrid" else limit,  # a single search fills the list alone
            "limit": limit,
        }
        with self._pool.connection() as connection, connection.transaction():
            connection.execute("SET TRANSACTION READ ONLY")
            if mode != "words":
                connection.execute(INDEX_SETTINGS)
            rows = (
                connection.cursor(row_factory=dict_row)
                .execute(HYBRID_SQL.encode(), parameters, prepare=False)
                .fetchall()
            )
        return [Hit(Chunk(r["chunk_id"], r["source_id"], r["title"], r["body"]), r["score"]) for r in rows]

    def chunks_of(self, source_ids: Collection[str], roles: Collection[str], as_of: date) -> list[Chunk]:
        """Whole documents, still behind the same access filter."""
        if not source_ids or not roles:
            return []
        with self._pool.connection() as connection, connection.transaction():
            connection.execute("SET TRANSACTION READ ONLY")
            rows = connection.execute(
                """
                SELECT chunk_id, source_id, title, body FROM rag.chunk
                WHERE source_id = ANY(%s) AND allowed_roles && %s::text[]
                  AND valid_from <= %s AND (valid_to IS NULL OR valid_to > %s)
                ORDER BY chunk_id
                """,
                (list(source_ids), sorted(roles), as_of, as_of),
            ).fetchall()
        return sorted((Chunk(*row) for row in rows), key=chunk_sort_key)

    def check(self) -> None:
        """Refuse to compare vectors that come from different spaces: the distances would mean nothing."""
        try:
            with self._pool.connection() as connection:
                models = [r[0] for r in connection.execute("SELECT DISTINCT embedding_model FROM rag.chunk")]
        except psycopg.errors.UndefinedTable as error:
            raise SearchError("the index table is missing: run `answers migrate`") from error
        if not models:
            raise SearchError("the index is empty: run `answers ingest`")
        foreign = sorted(model for model in models if family_of(model) != self._family)
        if foreign:
            raise SearchError(
                f"the index was embedded with {', '.join(foreign)}, which cannot be compared with {self._family}"
            )
