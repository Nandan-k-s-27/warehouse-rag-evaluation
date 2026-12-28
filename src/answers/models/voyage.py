"""The hosted Voyage models, over their REST API."""

import math
import secrets
import time
from collections.abc import Sequence
from typing import Any, Self

import httpx2 as httpx

from answers.config import DIMENSIONS
from answers.models.base import Embedded, ModelError, Scored, family_of

RETRY_STATUS = frozenset({429, 500, 502, 503, 504})
MAX_EMBED_BATCH = 128
MAX_RERANK_DOCS = 1000
MAX_RETRY_AFTER_SECONDS = 30.0
MAX_RETRY_DEADLINE_SECONDS = 60.0


def _parse_retry_after(raw: str | None) -> float | None:
    if not raw:
        return None
    try:
        seconds = float(raw.strip())
    except ValueError:
        return None
    if not math.isfinite(seconds) or seconds < 0:
        return None
    return min(seconds, MAX_RETRY_AFTER_SECONDS)


def _as_finite_float(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ModelError(f"Voyage returned non-numeric {label}")
    number = float(value)
    if not math.isfinite(number):
        raise ModelError(f"Voyage returned non-finite {label}")
    return number


def _as_index(value: Any, count: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < count:
        raise ModelError(f"Voyage returned invalid item index: {value!r}")
    return value


def _total_tokens(payload: dict[str, Any], path: str) -> int:
    usage = payload["usage"]
    if not isinstance(usage, dict):
        raise ModelError(f"Voyage {path} returned invalid usage object")
    total = usage["total_tokens"]
    if isinstance(total, bool) or not isinstance(total, int) or total < 0:
        raise ModelError(f"Voyage {path} returned invalid total_tokens: {total!r}")
    return total


class VoyageClient:
    def __init__(self, api_key: str, transport: httpx.BaseTransport | None = None, attempts: int = 4) -> None:
        if attempts < 1:
            raise ValueError("attempts must be at least 1")
        self._http = httpx.Client(
            base_url="https://api.voyageai.com/v1",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=30,
            limits=httpx.Limits(max_connections=16, max_keepalive_connections=8),
            transport=transport,
        )
        self._attempts = attempts

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        reason = ""
        last_error: Exception | None = None
        retry_after: float | None = None
        deadline = time.monotonic() + MAX_RETRY_DEADLINE_SECONDS
        for attempt in range(self._attempts):
            if attempt:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                if retry_after is not None:
                    delay = retry_after
                else:
                    delay = min(2 ** (attempt - 1), 8) + secrets.randbelow(250) / 1000.0
                time.sleep(min(delay, remaining))
            retry_after = None
            try:
                response = self._http.post(path, json=body)
            except httpx.TransportError as error:
                reason = type(error).__name__
                last_error = error
                continue
            if response.is_success:
                try:
                    payload = response.json()
                except ValueError as error:
                    raise ModelError(f"Voyage {path} returned invalid JSON") from error
                if not isinstance(payload, dict):
                    raise ModelError(f"Voyage {path} returned non-object JSON")
                return payload
            reason = f"HTTP {response.status_code}"
            last_error = None
            if response.status_code not in RETRY_STATUS:
                break
            if response.status_code == 429:
                retry_after = _parse_retry_after(response.headers.get("retry-after"))
        raise ModelError(f"Voyage {path} failed: {reason}") from last_error


class VoyageEmbedder:
    is_paid = True

    def __init__(self, client: VoyageClient, model: str) -> None:
        self.model = model
        self.family = family_of(model)
        self._client = client

    def _embed(self, texts: Sequence[str], input_type: str) -> Embedded:
        if not texts:
            return Embedded([], 0)
        vectors: list[list[float]] = []
        tokens = 0
        for start in range(0, len(texts), MAX_EMBED_BATCH):
            batch = list(texts[start : start + MAX_EMBED_BATCH])
            body = {
                "input": batch,
                "model": self.model,
                "input_type": input_type,
                "output_dimension": DIMENSIONS,
                "truncation": False,  # a text that is cut without notice would be searched wrongly
            }
            payload = self._client.post("/embeddings", body)
            try:
                items = payload["data"]
                if not isinstance(items, list) or len(items) != len(batch):
                    raise ModelError("Voyage /embeddings returned unexpected item count")
                by_index: dict[int, list[float]] = {}
                for item in items:
                    if not isinstance(item, dict):
                        raise ModelError("Voyage /embeddings returned non-object item")
                    index = _as_index(item["index"], len(batch))
                    if index in by_index:
                        raise ModelError(f"Voyage /embeddings returned duplicate index: {index}")
                    raw_vector = item["embedding"]
                    if not isinstance(raw_vector, list) or len(raw_vector) != DIMENSIONS:
                        raise ModelError(f"Voyage /embeddings expected {DIMENSIONS}-dimensional vector")
                    by_index[index] = [_as_finite_float(value, "embedding value") for value in raw_vector]
                vectors.extend(by_index[i] for i in range(len(batch)))
                tokens += _total_tokens(payload, "/embeddings")
            except (KeyError, TypeError, ValueError) as error:
                raise ModelError(f"Voyage /embeddings returned invalid payload: {error}") from error
        return Embedded(vectors, tokens)

    def embed_documents(self, texts: Sequence[str]) -> Embedded:
        return self._embed(texts, "document")

    def embed_query(self, text: str) -> Embedded:
        return self._embed([text], "query")


class VoyageReranker:
    is_paid = True

    def __init__(self, client: VoyageClient, model: str) -> None:
        self.model = model
        self._client = client

    def score(self, question: str, texts: Sequence[str]) -> Scored:
        if not texts:
            return Scored([])
        if len(texts) > MAX_RERANK_DOCS:
            raise ModelError(f"Voyage /rerank accepts at most {MAX_RERANK_DOCS} documents, got {len(texts)}")
        payload = self._client.post("/rerank", {"query": question, "documents": list(texts), "model": self.model})
        try:
            items = payload["data"]
            if not isinstance(items, list) or len(items) != len(texts):
                raise ModelError("Voyage /rerank returned unexpected item count")
            by_index: dict[int, float] = {}
            for item in items:
                if not isinstance(item, dict):
                    raise ModelError("Voyage /rerank returned non-object item")
                index = _as_index(item["index"], len(texts))
                if index in by_index:
                    raise ModelError(f"Voyage /rerank returned duplicate index: {index}")
                by_index[index] = _as_finite_float(item["relevance_score"], "relevance_score")
            scores = [by_index[i] for i in range(len(texts))]
            tokens = _total_tokens(payload, "/rerank")
        except (KeyError, TypeError, ValueError) as error:
            raise ModelError(f"Voyage /rerank returned invalid payload: {error}") from error
        return Scored(scores, tokens)
