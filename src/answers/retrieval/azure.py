"""The same search on Azure AI Search. The service merges words and vectors with the same method."""

import math
import re
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from datetime import date
from typing import Any, Protocol, Self
from urllib.parse import urlsplit

import psycopg

from answers.config import DIMENSIONS, Settings
from answers.domain import Chunk, Hit, Mode
from answers.models.base import family_of
from answers.retrieval.search import SearchError, chunk_sort_key

NEIGHBOURS = 50  # the documented default for hybrid queries
CHUNK_BATCH_SIZE = 500  # stay well under Azure's 1,000-document / 16 MB action batch cap
FIELDS = ["chunk_id", "source_id", "title", "body"]
SOURCE_ID_RE = re.compile(r"[a-z0-9]+(-[a-z0-9]+)*")
ROLE_RE = re.compile(r"[a-z][a-z_]*")
LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


class _IndexingResult(Protocol):
    @property
    def key(self) -> str: ...

    @property
    def succeeded(self) -> bool: ...


class _SearchClient(Protocol):
    def search(self, **options: Any) -> Iterable[Mapping[str, Any]]: ...


class _WritableSearchClient(_SearchClient, Protocol):
    def merge_or_upload_documents(
        self, documents: list[dict[Any, Any]], **kwargs: Any
    ) -> Sequence[_IndexingResult]: ...

    def delete_documents(self, documents: list[dict[Any, Any]], **kwargs: Any) -> Sequence[_IndexingResult]: ...


@contextmanager
def _azure_errors() -> Iterator[None]:
    """A failure of the service is a `SearchError`. The text of the SDK error stays out: it can hold addresses."""
    try:
        from azure.core.exceptions import AzureError
    except ImportError:  # without the SDK there are no SDK errors
        yield
        return
    try:
        yield
    except AzureError as error:
        status = getattr(error, "status_code", None)
        detail = f"HTTP {status}, " if status else ""
        raise SearchError(f"Azure AI Search failed: {detail}{type(error).__name__}") from error


def _instant(day: date) -> str:
    return f"{day.isoformat()}T00:00:00Z"


def _escape_odata(value: str) -> str:
    return value.replace("'", "''")


def _validate_endpoint(settings: Settings) -> str:
    endpoint = settings.azure_search_endpoint
    if not endpoint:
        raise SearchError("set ANSWERS_AZURE_SEARCH_ENDPOINT to use Azure AI Search")
    parsed = urlsplit(endpoint)
    if not parsed.hostname:
        raise SearchError("ANSWERS_AZURE_SEARCH_ENDPOINT must be a valid URL")
    if parsed.scheme == "https" or (parsed.scheme == "http" and parsed.hostname in LOOPBACK_HOSTS):
        return endpoint
    raise SearchError("ANSWERS_AZURE_SEARCH_ENDPOINT must use https://")


def access_filter(roles: Collection[str], as_of: date) -> str:
    """OData text for the rules that `hybrid.sql` has in `visible`. Azure applies it before both searches."""
    if not roles:
        return "false"
    for role in roles:
        if not ROLE_RE.fullmatch(role):
            raise ValueError(f"not a role name: {role!r}")
    allowed = ",".join(_escape_odata(role) for role in sorted(roles))
    day = _instant(as_of)
    return (
        f"allowed_roles/any(r: search.in(r, '{allowed}', ',')) and valid_from le {day} "
        f"and (valid_to eq null or valid_to gt {day})"
    )


def document_key(chunk_id: str) -> str:
    """Azure keys may not contain a hash sign; escape `_` -> `_u` and `#` -> `__` reversibly."""
    return chunk_id.replace("_", "_u").replace("#", "__")


def build_index(name: str, *, include_model: bool = False) -> Any:
    from azure.search.documents.indexes.models import (
        HnswAlgorithmConfiguration,
        SearchableField,
        SearchField,
        SearchFieldDataType,
        SearchIndex,
        SimpleField,
        VectorSearch,
        VectorSearchProfile,
    )

    text = SearchFieldDataType.String
    fields: list[Any] = [
        SimpleField(name="key", type=text, key=True),
        SimpleField(name="chunk_id", type=text),
        SimpleField(name="source_id", type=text, filterable=True),
        SearchableField(name="title", type=text, analyzer_name="en.microsoft"),
        SearchableField(name="body", type=text, analyzer_name="en.microsoft"),
        SimpleField(name="allowed_roles", type=SearchFieldDataType.Collection(text), filterable=True),
        SimpleField(name="valid_from", type=SearchFieldDataType.DateTimeOffset, filterable=True),
        SimpleField(name="valid_to", type=SearchFieldDataType.DateTimeOffset, filterable=True),
        SearchField(
            name="embedding",
            type=SearchFieldDataType.Collection(SearchFieldDataType.Single),
            searchable=True,
            hidden=True,
            vector_search_dimensions=DIMENSIONS,
            vector_search_profile_name="hnsw",
        ),
    ]
    if include_model:
        fields.append(SimpleField(name="embedding_model", type=text, filterable=True, facetable=True))
    return SearchIndex(
        name=name,
        fields=fields,
        vector_search=VectorSearch(
            algorithms=[HnswAlgorithmConfiguration(name="hnsw-cosine")],
            profiles=[VectorSearchProfile(name="hnsw", algorithm_configuration_name="hnsw-cosine")],
        ),
    )


def _credential(settings: Settings) -> Any:
    if settings.azure_search_api_key:
        from azure.core.credentials import AzureKeyCredential

        return AzureKeyCredential(settings.azure_search_api_key.get_secret_value())
    from azure.identity import DefaultAzureCredential

    return DefaultAzureCredential()


def connect(settings: Settings) -> Any:
    from azure.search.documents import SearchClient

    endpoint = _validate_endpoint(settings)
    # The defaults wait for minutes, while a question (or the readiness check, which holds a lock) waits for us.
    # No retry after an HTTP error: the SDK sleeps as long as `Retry-After` asks, and no timeout cuts that short.
    return SearchClient(
        endpoint,
        settings.azure_search_index,
        _credential(settings),
        connection_timeout=5,
        read_timeout=10,
        retry_total=2,
        retry_status=0,
    )


def upload_rows(rows: Iterable[tuple[Any, ...]]) -> list[dict[str, Any]]:
    documents: list[dict[str, Any]] = []
    seen_keys: dict[str, str] = {}
    for row in rows:
        if len(row) == 8:
            chunk_id, source_id, title, body, roles, valid_from, valid_to, embedding = row
            embedding_model = None
        elif len(row) == 9:
            chunk_id, source_id, title, body, roles, valid_from, valid_to, embedding, embedding_model = row
        else:
            raise ValueError(f"expected 8 or 9 columns per row, got {len(row)}")
        key = document_key(chunk_id)
        if key in seen_keys and seen_keys[key] != chunk_id:
            raise SearchError(f"Azure key collision between {seen_keys[key]!r} and {chunk_id!r}")
        seen_keys[key] = chunk_id
        document: dict[str, Any] = {
            "key": key,
            "chunk_id": chunk_id,
            "source_id": source_id,
            "title": title,
            "body": body,
            "allowed_roles": roles,
            "valid_from": _instant(valid_from),
            "valid_to": _instant(valid_to) if valid_to else None,
            "embedding": [float(value) for value in embedding.strip("[]").split(",")],
        }
        if embedding_model is not None:
            document["embedding_model"] = embedding_model
        documents.append(document)
    return documents


def _check_results(results: Sequence[_IndexingResult], action: str) -> None:
    failed = [result.key for result in results if not result.succeeded]
    if failed:
        raise SearchError(f"Azure rejected {len(failed)} chunks during {action}, for example {failed[0]}")


def _upload_batches(client: _WritableSearchClient, documents: Sequence[dict[str, Any]]) -> None:
    for start in range(0, len(documents), CHUNK_BATCH_SIZE):
        batch = list(documents[start : start + CHUNK_BATCH_SIZE])
        _check_results(client.merge_or_upload_documents(batch), "upload")


def _delete_batches(client: _WritableSearchClient, keys: Sequence[str]) -> None:
    for start in range(0, len(keys), CHUNK_BATCH_SIZE):
        batch = [{"key": item} for item in keys[start : start + CHUNK_BATCH_SIZE]]
        _check_results(client.delete_documents(batch), "delete")


def publish(connection: psycopg.Connection[Any], settings: Settings) -> int:
    """Copy the chunks from Postgres, with their vectors, so that both backends search the same data."""
    from azure.search.documents import SearchClient
    from azure.search.documents.indexes import SearchIndexClient

    endpoint = _validate_endpoint(settings)
    rows = connection.execute(
        "SELECT chunk_id, source_id, title, body, allowed_roles, valid_from, valid_to, "
        "embedding::text, embedding_model FROM rag.chunk"
    ).fetchall()
    if not rows:  # publishing nothing would delete every document in the remote index
        raise SearchError("there is nothing to publish: run `answers ingest` first")
    models = {row[8] for row in rows if len(row) > 8 and row[8]}
    if len({family_of(model) for model in models}) > 1:
        raise SearchError(f"cannot publish mixed embedding families: {', '.join(sorted(models))}")
    documents = upload_rows(rows)
    with _azure_errors(), ExitStack() as stack:
        credential = _credential(settings)
        if callable(getattr(credential, "close", None)):
            stack.callback(credential.close)
        index_client = stack.enter_context(SearchIndexClient(endpoint, credential))
        client = stack.enter_context(SearchClient(endpoint, settings.azure_search_index, credential))
        index_client.create_or_update_index(build_index(settings.azure_search_index, include_model=bool(models)))
        # Upload before deleting stale keys so a failed upload never leaves missing documents.
        _upload_batches(client, documents)
        wanted = {document["key"] for document in documents}
        # SearchItemPaged auto-paginates; leave top unset because top caps total results across pages.
        present = {row["key"] for row in client.search(search_text="*", select=["key"])}
        _delete_batches(client, sorted(present - wanted))
    return len(documents)


class AzureSearcher:
    def __init__(self, client: _SearchClient, family: str | None = None) -> None:
        self._client = client
        self._family = family

    def close(self) -> None:
        closer = getattr(self._client, "close", None)
        if callable(closer):
            closer()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def check(self, *, verify_family: bool = True) -> None:
        """Verify the index is non-empty and, optionally, compatible with this embedding family."""
        with _azure_errors():
            self._check(verify_family)

    def _check(self, verify_family: bool) -> None:
        probe = list(self._client.search(search_text="*", select=["chunk_id"], top=1))
        if not probe:
            raise SearchError("the index is empty: run `answers publish-azure`")
        if not verify_family or self._family is None:
            return
        http_errors: tuple[type[BaseException], ...] = ()
        try:
            from azure.core.exceptions import HttpResponseError

            http_errors = (HttpResponseError,)
        except ImportError:
            pass
        try:
            result = self._client.search(
                search_text="*", select=["embedding_model"], facets=["embedding_model,count:100"], top=0
            )
            get_facets = getattr(result, "get_facets", None)
            facets = get_facets() if callable(get_facets) else None
            if isinstance(facets, Mapping) and "embedding_model" in facets:
                models = {str(item["value"]) for item in facets["embedding_model"] if item.get("value")}
            else:
                models = {str(model) for row in result if (model := row.get("embedding_model"))}
        except http_errors as error:
            if getattr(error, "status_code", None) == 400 and "embedding_model" in str(error):
                return  # older 9-field index without embedding_model metadata
            raise
        foreign = sorted(model for model in models if family_of(model) != self._family)
        if foreign:
            raise SearchError(
                f"the index was embedded with {', '.join(foreign)}, which cannot be compared with {self._family}"
            )

    def search(
        self,
        question: str,
        vector: Sequence[float] | None,
        roles: Collection[str],
        as_of: date,
        mode: Mode,
        limit: int,
    ) -> list[Hit]:
        from azure.search.documents.models import VectorizedQuery

        if mode != "words" and vector is None:
            raise ValueError(f"mode {mode} needs a vector")
        if vector is not None and not all(math.isfinite(value) for value in vector):
            raise ValueError("query vector contains non-finite values")
        if not roles:
            return []
        queries = (
            [VectorizedQuery(vector=list(vector), k_nearest_neighbors=max(NEIGHBOURS, limit), fields="embedding")]
            if vector is not None and mode != "words"
            else None
        )
        with _azure_errors():  # the rows are fetched while they are read
            rows = self._client.search(
                search_text=question if mode != "vectors" else None,
                vector_queries=queries,
                filter=access_filter(roles, as_of),
                vector_filter_mode="preFilter" if queries else None,
                select=FIELDS,
                top=limit,
            )
            return [Hit(Chunk(*(row[name] for name in FIELDS)), float(row["@search.score"])) for row in rows]

    def chunks_of(self, source_ids: Collection[str], roles: Collection[str], as_of: date) -> list[Chunk]:
        if not source_ids:
            return []
        for source_id in source_ids:
            if not SOURCE_ID_RE.fullmatch(source_id):
                raise ValueError(f"not a source id: {source_id!r}")
        if not roles:
            return []
        wanted = ",".join(_escape_odata(source_id) for source_id in sorted(source_ids))
        with _azure_errors():
            rows = self._client.search(
                search_text="*",
                filter=f"(search.in(source_id, '{wanted}', ',')) and {access_filter(roles, as_of)}",
                select=FIELDS,
            )
            return sorted((Chunk(*(row[name] for name in FIELDS)) for row in rows), key=chunk_sort_key)
