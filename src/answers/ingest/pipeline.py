"""Bring the chunk table in line with the documents, and embed only what changed."""

import hashlib
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import date
from typing import Any

import numpy as np
import psycopg
import structlog

from answers.domain import Chunk, Document
from answers.ingest.chunking import chunk_document
from answers.models.base import Embedder

log = structlog.get_logger()

SELECT_EXISTING = """
SELECT chunk_id, content_hash, embedding_model, owner, allowed_roles, valid_from, valid_to
FROM rag.chunk
"""

UPSERT = """
INSERT INTO rag.chunk (chunk_id, source_id, title, body, owner, allowed_roles, valid_from, valid_to,
                       content_hash, embedding_model, embedding)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::vector)
ON CONFLICT (chunk_id) DO UPDATE SET
    title = EXCLUDED.title, body = EXCLUDED.body, owner = EXCLUDED.owner,
    allowed_roles = EXCLUDED.allowed_roles, valid_from = EXCLUDED.valid_from,
    valid_to = EXCLUDED.valid_to, content_hash = EXCLUDED.content_hash,
    embedding_model = EXCLUDED.embedding_model, embedding = EXCLUDED.embedding, updated_at = now()
"""

# Updates metadata only for unchanged chunks whose access fields drifted (order-insensitive on roles).
UPDATE_ACCESS = """
UPDATE rag.chunk
SET owner = %s, allowed_roles = %s, valid_from = %s, valid_to = %s, updated_at = now()
WHERE chunk_id = %s
"""

_MAX_INGEST_ATTEMPTS = 3


@dataclass(frozen=True)
class IngestReport:
    documents: int
    chunks: int
    embedded: int
    access_updated: int
    deleted: int
    tokens: int


@dataclass(frozen=True)
class _StoredRow:
    content_hash: str
    embedding_model: str
    owner: str
    allowed_roles: frozenset[str]
    valid_from: date
    valid_to: date | None


def content_hash(chunk: Chunk) -> str:
    return hashlib.sha256(chunk.text.encode()).hexdigest()


def vector_literal(vector: Sequence[float]) -> str:
    values: list[str] = []
    for value in vector:
        if isinstance(value, (bool, np.bool_)) or not math.isfinite(value):
            raise ValueError(f"vector contains non-finite value: {value!r}")
        values.append(f"{float(value):.7g}")
    return "[" + ",".join(values) + "]"


def _read_stored(connection: psycopg.Connection[Any]) -> dict[str, _StoredRow]:
    rows = connection.execute(SELECT_EXISTING).fetchall()
    return {
        chunk_id: _StoredRow(digest, model, owner, frozenset(roles), valid_from, valid_to)
        for chunk_id, digest, model, owner, roles, valid_from, valid_to in rows
    }


def _needs_embed(row: _StoredRow | None, digest: str, model: str) -> bool:
    return row is None or row.content_hash != digest or row.embedding_model != model


def _access_differs(row: _StoredRow, document: Document) -> bool:
    return (
        row.owner != document.owner
        or row.allowed_roles != frozenset(document.allowed_roles)
        or row.valid_from != document.valid_from
        or row.valid_to != document.valid_to
    )


def _vacuum(connection: psycopg.Connection[Any]) -> None:
    """Remove replaced rows from the vector index at once.

    Until then they take places in the approximate search, and real chunks go missing from the results. In a test
    with many dead rows the hit rate fell from 100% to 89%.

    Caller must not hold an open transaction; `autocommit` is temporarily enabled and always restored.
    """
    before = connection.autocommit
    try:
        connection.autocommit = True
        connection.execute("VACUUM (ANALYZE) rag.chunk")
    except psycopg.Error as error:
        log.warning("vacuum_failed", error=str(error))
    finally:
        connection.autocommit = before


def ingest(
    connection: psycopg.Connection[Any],
    documents: list[Document],
    embedder: Embedder,
    chunk_tokens: int,
    *,
    allow_empty: bool = False,
) -> IngestReport:
    """Bring `rag.chunk` in line with `documents`, embedding outside locks and transactions.

    If `connection` already has an open transaction, changes join it as a savepoint without committing or running
    `VACUUM`. Otherwise the write transaction commits on exit and `VACUUM (ANALYZE)` runs when rows changed.
    """
    if not documents and not allow_empty:
        raise ValueError("documents must not be empty (pass allow_empty=True to clear all chunks)")
    seen_ids: set[str] = set()
    for document in documents:
        if document.source_id in seen_ids:
            raise ValueError(f"two documents share a source_id: {document.source_id}")
        seen_ids.add(document.source_id)

    chunks = {c.chunk_id: (c, d) for d in documents for c in chunk_document(d, chunk_tokens)}
    digests = {chunk_id: content_hash(chunk) for chunk_id, (chunk, _) in chunks.items()}
    outer_tx = connection.info.transaction_status != psycopg.pq.TransactionStatus.IDLE

    cached_vectors: dict[tuple[str, str], list[float]] = {}
    tokens = 0
    embedded_count = 0
    access_updated = 0
    deleted = 0

    for _attempt in range(_MAX_INGEST_ATTEMPTS):
        with connection.transaction():
            snapshot = _read_stored(connection)
        to_embed = [
            (chunk, document)
            for chunk_id, (chunk, document) in chunks.items()
            if _needs_embed(snapshot.get(chunk_id), digests[chunk_id], embedder.model)
            and (chunk_id, digests[chunk_id]) not in cached_vectors
        ]
        if to_embed:
            result = embedder.embed_documents([chunk.text for chunk, _ in to_embed])
            for (chunk, _), vector in zip(to_embed, result.vectors, strict=True):
                cached_vectors[chunk.chunk_id, digests[chunk.chunk_id]] = vector
            tokens += result.tokens

        with connection.transaction():
            connection.execute("LOCK TABLE rag.chunk IN SHARE ROW EXCLUSIVE MODE")  # one ingestion at a time
            stored = _read_stored(connection)
            needed = [
                (chunk, document)
                for chunk_id, (chunk, document) in chunks.items()
                if _needs_embed(stored.get(chunk_id), digests[chunk_id], embedder.model)
            ]
            if any((chunk.chunk_id, digests[chunk.chunk_id]) not in cached_vectors for chunk, _ in needed):
                if outer_tx:
                    raise RuntimeError(
                        "rag.chunk changed concurrently during ingestion inside an outer transaction; retry"
                    )
                continue  # concurrent writer altered rows while embedding; release lock and retry

            upserted_ids = {chunk.chunk_id for chunk, _ in needed}
            if needed:
                with connection.cursor() as cursor:
                    cursor.executemany(
                        UPSERT,
                        [
                            (
                                c.chunk_id, c.source_id, c.title, c.body, d.owner, list(d.allowed_roles),
                                d.valid_from, d.valid_to, digests[c.chunk_id], embedder.model,
                                vector_literal(cached_vectors[c.chunk_id, digests[c.chunk_id]]),
                            )
                            for c, d in needed
                        ],
                    )  # fmt: skip

            access_updates = [
                (d.owner, list(d.allowed_roles), d.valid_from, d.valid_to, chunk_id)
                for chunk_id, (_, d) in chunks.items()
                if chunk_id not in upserted_ids
                and (row := stored.get(chunk_id)) is not None
                and _access_differs(row, d)
            ]
            if access_updates:
                with connection.cursor() as cursor:
                    cursor.executemany(UPDATE_ACCESS, access_updates)

            deleted = connection.execute(
                "DELETE FROM rag.chunk WHERE NOT (chunk_id = ANY(%s))", (list(chunks),)
            ).rowcount
            embedded_count = len(needed)
            access_updated = len(access_updates)
            break
    else:
        raise RuntimeError("rag.chunk changed concurrently during ingestion; retry")

    if not outer_tx and (embedded_count or access_updated or deleted):
        _vacuum(connection)

    report = IngestReport(
        documents=len(documents),
        chunks=len(chunks),
        embedded=embedded_count,
        access_updated=access_updated,
        deleted=deleted,
        tokens=tokens,
    )
    log.info("ingested", **asdict(report))
    return report
