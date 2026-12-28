"""The HTTP API. Who is asking comes from the token, never from the request body."""

import hashlib
import hmac
import re
import threading
import time
import uuid
from collections.abc import AsyncIterator, Mapping
from contextlib import ExitStack, asynccontextmanager
from decimal import Decimal
from typing import Annotated, Any

import psycopg
import structlog
from fastapi import Depends, FastAPI, HTTPException, Path, Request, status
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool, PoolTimeout
from pydantic import BaseModel, ConfigDict, Field
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from answers import logs
from answers.claude import ClaudeError
from answers.config import Settings, get_settings
from answers.db import open_pool
from answers.domain import Status, User
from answers.factory import build_service
from answers.guards import InputRejected
from answers.limits import LimitReached, Limits
from answers.metrics import CATALOG, MetricRequest
from answers.models.base import ModelError
from answers.retrieval.search import SearchError
from answers.service import AnswerService, Outcome

log = structlog.get_logger()
bearer = HTTPBearer(auto_error=False)

SOURCE_ID_PATTERN = r"^[a-z0-9]+(-[a-z0-9]+)*$"
ROLE_PATTERN = re.compile(r"^[a-z][a-z_]*$")
REQUEST_ID_PATTERN = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
CONTENT_LENGTH_PATTERN = re.compile(r"^[0-9]+$")
MAX_BODY_BYTES = 16 * 1024
READYZ_CACHE_TTL_SECONDS = 2.0
# Questions worked on at once. Well below the 40 threads of the server, which other requests also need.
MAX_IN_FLIGHT_ASKS = 8
BUSY_RETRY_AFTER_SECONDS = 5
# The names in the location of a validation error that are ours. Any other was typed by the caller.
LOCATION_NAMES = frozenset({"body", "query", "path", "header", "cookie", "question", "source_id"})
DOCS_PATHS = frozenset({"/docs", "/docs/oauth2-redirect", "/redoc"})
STRICT_CSP = "default-src 'none'; frame-ancestors 'none'"
DOCS_CSP = (
    "default-src 'self' https://cdn.jsdelivr.net; "
    "img-src 'self' data: https://fastapi.tiangolo.com; "
    "style-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; "
    "script-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; "
    "frame-ancestors 'none'"
)


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(
        min_length=1,
        max_length=4000,
        description=(
            "The question to answer. Runtime length is enforced by Settings.max_question_chars after cleanup."
        ),
        examples=["What is the return window for electronics?"],
    )


class Source(BaseModel):
    chunk_id: str
    title: str
    quote: str


class MetricDetail(BaseModel):
    request: MetricRequest
    value: Decimal
    unit: str
    sql: str


class AskResponse(BaseModel):
    answer_id: str
    status: Status
    answer: str
    route: str
    sources: list[Source]
    metric: MetricDetail | None
    model: str
    cost_usd: float
    latency_ms: dict[str, float]


class MetricInfo(BaseModel):
    name: str
    title: str
    unit: str
    description: str


class SourceText(BaseModel):
    source_id: str
    title: str
    body: str


class Health(BaseModel):
    status: str


# Async, like current_user: the way to a refused question must not wait for a thread.
async def _settings(request: Request) -> Settings:
    settings: Settings = request.app.state.settings
    return settings


async def _service(request: Request) -> AnswerService:
    service: AnswerService = request.app.state.service
    return service


def _pool(request: Request) -> ConnectionPool[psycopg.Connection[Any]] | None:
    pool: ConnectionPool[psycopg.Connection[Any]] | None = getattr(request.app.state, "pool", None)
    return pool


def _parse_token_entry(entry: Any) -> User | None:
    if isinstance(entry, Mapping):
        raw_user = entry.get("user")
        raw_roles = entry.get("roles")
    else:
        raw_user = getattr(entry, "user", None)
        raw_roles = getattr(entry, "roles", None)
    if (
        not isinstance(raw_user, str)
        or not raw_user.strip()
        or isinstance(raw_roles, str | bytes)
        or not isinstance(raw_roles, list | tuple | set | frozenset)
        or not raw_roles
        or not all(isinstance(role, str) and ROLE_PATTERN.fullmatch(role) for role in raw_roles)
    ):
        return None
    return User(raw_user.strip(), frozenset(raw_roles))


async def current_user(
    settings: Annotated[Settings, Depends(_settings)],
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
) -> User:
    """The settings hold only hashes, so reading them does not give anybody access."""
    has_token = bool(credentials and credentials.credentials)
    digest = hashlib.sha256(credentials.credentials.encode()).hexdigest() if has_token and credentials else ""
    digest_bytes = digest.encode("utf-8")
    matched: Any = None
    for stored_digest, entry in settings.api_tokens.items():
        if hmac.compare_digest(stored_digest.encode("utf-8"), digest_bytes):
            matched = entry
    if not has_token or matched is None:
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED, "A valid token is needed.", {"WWW-Authenticate": "Bearer"}
        )
    user = _parse_token_entry(matched)
    if user is None:
        log.error("invalid_token_entry")
        raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, "Internal server error.")
    return user


SettingsDep = Annotated[Settings, Depends(_settings)]
Service = Annotated[AnswerService, Depends(_service)]
PoolDep = Annotated[ConnectionPool[psycopg.Connection[Any]] | None, Depends(_pool)]
CurrentUser = Annotated[User, Depends(current_user)]


def _to_response(outcome: Outcome) -> AskResponse:
    result = outcome.metric
    return AskResponse(
        answer_id=outcome.answer_id,
        status=outcome.status,
        answer=outcome.text,
        route=outcome.route,
        sources=[Source(chunk_id=c.chunk_id, title=c.title, quote=c.quote) for c in outcome.citations],
        metric=(
            MetricDetail(request=result.request, value=result.value, unit=result.unit, sql=result.sql)
            if result
            else None
        ),
        model=outcome.model,
        cost_usd=outcome.cost_usd,
        latency_ms=outcome.latency_ms,
    )


def _count_request(
    answers: AnswerService,
    settings: Settings,
    pool: ConnectionPool[psycopg.Connection[Any]] | None,
    user: User,
) -> None:
    limits = getattr(answers, "_limits", None)
    if isinstance(limits, Limits):
        limits.count_request(user.name)
    elif pool is not None:
        Limits(pool, settings.requests_per_minute, settings.daily_spend_limit_usd).count_request(user.name)


def _record_metadata(
    pool: ConnectionPool[psycopg.Connection[Any]] | None,
    user: User,
    *,
    question_id: str,
    route: str,
    outcome_status: Status,
    chunk_ids: list[str],
    model: str,
    elapsed_ms: float,
) -> None:
    row: dict[str, Any] = {
        "answer_id": str(uuid.uuid4()),
        "question_id": question_id,
        "user_name": user.name,
        "roles": sorted(user.roles),
        "route": route,
        "metric": None,
        "status": outcome_status,
        "chunk_ids": chunk_ids,
        "model": model,
        "fallback_used": False,
        "input_tokens": 0,
        "output_tokens": 0,
        "cost_usd": 0.0,
        "latency_ms": {"total": round(elapsed_ms, 1)},
    }
    if pool is not None:
        try:
            with pool.connection() as connection:
                connection.execute(
                    """
                    INSERT INTO ops.answer_log (
                        answer_id, question_id, user_name, roles, route, metric, status,
                        chunk_ids, model, fallback_used, input_tokens, output_tokens, cost_usd, latency_ms
                    ) VALUES (
                        %(answer_id)s, %(question_id)s, %(user_name)s, %(roles)s, %(route)s, %(metric)s,
                        %(status)s, %(chunk_ids)s, %(model)s, %(fallback_used)s, %(input_tokens)s,
                        %(output_tokens)s, %(cost_usd)s, %(latency_ms)s
                    )
                    """,
                    {**row, "latency_ms": Jsonb(row["latency_ms"])},
                )
        except (psycopg.Error, PoolTimeout) as error:
            log.error("audit_log_failed", kind=type(error).__name__, question_id=question_id)
    log.info("endpoint_accessed", **row)


def _header_values(scope: Scope, name: bytes) -> list[str]:
    lowered = name.lower()
    return [str(value.decode("latin-1")) for key, value in scope.get("headers", ()) if key.lower() == lowered]


def _header_value(scope: Scope, name: bytes) -> str | None:
    values = _header_values(scope, name)
    return values[0] if values else None


def _replace_header(headers: list[tuple[bytes, bytes]], name: bytes, value: bytes) -> list[tuple[bytes, bytes]]:
    lowered = name.lower()
    updated = [(k, v) for k, v in headers if k.lower() != lowered]
    updated.append((lowered, value))
    return updated


class _BodySizeLimitMiddleware:
    def __init__(self, app: ASGIApp, max_bytes: int = MAX_BODY_BYTES) -> None:
        self._app = app
        self._max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or not scope.get("path", "").startswith("/v1/"):
            await self._app(scope, receive, send)
            return

        content_lengths = _header_values(scope, b"content-length")
        if len(content_lengths) > 1:
            response = JSONResponse({"detail": "Duplicate Content-Length header."}, status.HTTP_400_BAD_REQUEST)
            await response(scope, receive, send)
            return
        if content_lengths:
            raw_length = content_lengths[0]
            if not CONTENT_LENGTH_PATTERN.fullmatch(raw_length):
                response = JSONResponse({"detail": "Invalid Content-Length header."}, status.HTTP_400_BAD_REQUEST)
                await response(scope, receive, send)
                return
            declared = int(raw_length)
            if declared > self._max_bytes:
                response = JSONResponse({"detail": "Request body too large."}, status.HTTP_413_CONTENT_TOO_LARGE)
                await response(scope, receive, send)
                return

        chunks: list[bytes] = []
        total = 0
        more_body = True
        disconnected = False
        while more_body:
            message = await receive()
            if message["type"] == "http.disconnect":
                disconnected = True
                break
            chunk = message.get("body", b"")
            total += len(chunk)
            if total > self._max_bytes:
                response = JSONResponse({"detail": "Request body too large."}, status.HTTP_413_CONTENT_TOO_LARGE)
                await response(scope, receive, send)
                return
            chunks.append(chunk)
            more_body = bool(message.get("more_body", False))

        body = b"".join(chunks)
        sent = False

        async def replay() -> Message:
            nonlocal sent
            if disconnected:
                return {"type": "http.disconnect"}
            if not sent:
                sent = True
                return {"type": "http.request", "body": body, "more_body": False}
            return await receive()

        await self._app(scope, replay, send)


class _ErrorShieldMiddleware:
    """Catch unhandled exceptions inside RequestID/SecurityHeaders so 500s keep headers and request_id."""

    def __init__(self, app: ASGIApp) -> None:
        self._app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return
        response_started = False

        async def send_tracked(message: Message) -> None:
            nonlocal response_started
            if message["type"] == "http.response.start":
                response_started = True
            await send(message)

        try:
            await self._app(scope, receive, send_tracked)
        except Exception as error:
            log.error("unhandled_error", **logs.error_fields(error))
            if response_started:
                raise
            response = JSONResponse({"detail": "Internal server error."}, status.HTTP_500_INTERNAL_SERVER_ERROR)
            await response(scope, receive, send)


class _SecurityHeadersMiddleware:
    def __init__(self, app: ASGIApp, enable_docs: bool) -> None:
        self._app = app
        self._enable_docs = enable_docs

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return
        path = scope.get("path", "")
        csp = DOCS_CSP if (self._enable_docs and path in DOCS_PATHS) else STRICT_CSP

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = list(message.get("headers", []))
                headers = _replace_header(headers, b"cache-control", b"no-store")
                headers = _replace_header(headers, b"x-content-type-options", b"nosniff")
                headers = _replace_header(headers, b"x-frame-options", b"DENY")
                headers = _replace_header(headers, b"referrer-policy", b"no-referrer")
                headers = _replace_header(headers, b"content-security-policy", csp.encode("ascii"))
                message = {**message, "headers": headers}
            await send(message)

        await self._app(scope, receive, send_with_headers)


class _RequestIDMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self._app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return
        raw_id = _header_value(scope, b"x-request-id")
        request_id = raw_id if (raw_id and REQUEST_ID_PATTERN.fullmatch(raw_id)) else str(uuid.uuid4())
        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(request_id=request_id)

        async def send_with_id(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = _replace_header(
                    list(message.get("headers", [])), b"x-request-id", request_id.encode("ascii")
                )
                message = {**message, "headers": headers}
            await send(message)

        try:
            await self._app(scope, receive, send_with_id)
        finally:
            structlog.contextvars.clear_contextvars()


def _check_backend_ready(
    settings: Settings,
    pool: ConnectionPool[psycopg.Connection[Any]] | None,
    service: AnswerService | None,
) -> None:
    if pool is None:
        raise RuntimeError("database pool unavailable")
    with pool.connection(timeout=2) as connection:
        row = connection.execute("SELECT 1 FROM rag.chunk LIMIT 1").fetchone()
        if row is None:
            raise RuntimeError("rag.chunk is empty")
    searcher = getattr(service, "_searcher", None)
    checker = getattr(searcher, "check", None)
    if callable(checker):
        checker()  # also refuses an index that was embedded with another family of models
    elif settings.search_backend == "azure":
        client = getattr(searcher, "_client", None)
        if client is None:
            raise RuntimeError("azure searcher unavailable")
        if next(iter(client.search(search_text="*", top=1, select=["chunk_id"])), None) is None:
            raise RuntimeError("azure index is empty")


def _add_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(RequestValidationError)
    def invalid(_: Request, error: RequestValidationError) -> JSONResponse:
        """Without the input: it may not fit in JSON (NaN, a lone surrogate), and it need not come back."""
        detail = [
            {
                "type": item["type"],
                "msg": item["msg"],
                "loc": [p if isinstance(p, int) or p in LOCATION_NAMES else "?" for p in item["loc"]],
            }
            for item in error.errors()
        ]
        return JSONResponse({"detail": detail}, status.HTTP_422_UNPROCESSABLE_CONTENT)

    @app.exception_handler(InputRejected)
    def rejected(_: Request, error: InputRejected) -> JSONResponse:
        return JSONResponse({"detail": str(error)}, status.HTTP_422_UNPROCESSABLE_CONTENT)

    @app.exception_handler(LimitReached)
    def limited(_: Request, error: LimitReached) -> JSONResponse:
        headers = {"Retry-After": str(error.retry_after)}
        return JSONResponse({"detail": str(error)}, status.HTTP_429_TOO_MANY_REQUESTS, headers)

    @app.exception_handler(ClaudeError)
    @app.exception_handler(ModelError)
    def upstream(_: Request, error: Exception) -> JSONResponse:
        log.error("upstream_failed", kind=type(error).__name__, reason=str(error))
        detail = "A model service did not respond. Please try again."
        return JSONResponse({"detail": detail}, status.HTTP_503_SERVICE_UNAVAILABLE, {"Retry-After": "10"})

    @app.exception_handler(SearchError)
    @app.exception_handler(psycopg.Error)
    @app.exception_handler(PoolTimeout)
    def backend(_: Request, error: Exception) -> JSONResponse:
        log.error("backend_failed", **logs.error_fields(error))
        detail = "The service is temporarily unavailable. Please try again."
        return JSONResponse({"detail": detail}, status.HTTP_503_SERVICE_UNAVAILABLE, {"Retry-After": "10"})

    @app.exception_handler(Exception)
    def unhandled(_: Request, error: Exception) -> JSONResponse:
        log.error("unhandled_error", **logs.error_fields(error))
        return JSONResponse({"detail": "Internal server error."}, status.HTTP_500_INTERNAL_SERVER_ERROR)


def _add_routes(app: FastAPI) -> None:
    @app.post("/v1/ask", tags=["answers"])
    async def ask(
        request: Request, body: AskRequest, user: CurrentUser, answers: Service, config: SettingsDep
    ) -> AskResponse:
        # Async, so that a question too many is refused without first waiting for a thread.
        slots: threading.Semaphore = request.app.state.ask_slots
        if not slots.acquire(blocking=False):
            log.warning("too_busy")
            raise HTTPException(
                status.HTTP_503_SERVICE_UNAVAILABLE,
                "The service is busy. Please try again.",
                {"Retry-After": str(BUSY_RETRY_AFTER_SECONDS)},
            )
        try:
            return _to_response(await run_in_threadpool(answers.ask, body.question, user, config.today()))
        finally:
            slots.release()

    @app.get("/v1/metrics", tags=["answers"])
    def metrics(user: CurrentUser, answers: Service, config: SettingsDep, pool: PoolDep) -> list[MetricInfo]:
        """The metrics that this user may read."""
        started = time.perf_counter()
        _count_request(answers, config, pool, user)
        items = [
            MetricInfo(name=m.name, title=m.title, unit=m.unit, description=m.description)
            for m in CATALOG.values()
            if user.roles & set(m.allowed_roles)
        ]
        _record_metadata(
            pool,
            user,
            question_id="api:metrics",
            route="metric",
            outcome_status="answered",
            chunk_ids=[],
            model="catalog",
            elapsed_ms=(time.perf_counter() - started) * 1000,
        )
        return items

    @app.get("/v1/sources/{source_id}", tags=["answers"])
    def source(
        source_id: Annotated[str, Path(pattern=SOURCE_ID_PATTERN)],
        user: CurrentUser,
        answers: Service,
        config: SettingsDep,
        pool: PoolDep,
    ) -> SourceText:
        """A whole document. One that the user may not read looks exactly like one that does not exist."""
        started = time.perf_counter()
        _count_request(answers, config, pool, user)
        chunks = answers.read_source(source_id, user, config.today())
        _record_metadata(
            pool,
            user,
            question_id="api:source",
            route="document",
            outcome_status="answered" if chunks else "not_found",
            chunk_ids=[chunk.chunk_id for chunk in chunks],
            model="source",
            elapsed_ms=(time.perf_counter() - started) * 1000,
        )
        if not chunks:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "There is no such document.")
        return SourceText(
            source_id=source_id, title=chunks[0].title, body="\n\n".join(chunk.body for chunk in chunks)
        )

    @app.get("/healthz", tags=["operations"])
    async def alive() -> Health:  # async: answers also when every thread is taken
        return Health(status="ok")

    @app.get("/readyz", tags=["operations"])
    def ready(request: Request, config: SettingsDep, pool: PoolDep) -> Health:
        now = time.monotonic()
        lock: threading.Lock = request.app.state.readyz_lock
        with lock:
            cached: tuple[float, bool] | None = request.app.state.readyz_cache
            if cached is not None and (now - cached[0]) < READYZ_CACHE_TTL_SECONDS:
                if cached[1]:
                    return Health(status="ok")
                raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "The database is not reachable.")
            try:
                _check_backend_ready(config, pool, getattr(request.app.state, "service", None))
            except Exception as error:
                log.warning("not_ready", kind=type(error).__name__)
                request.app.state.readyz_cache = (now, False)
                raise HTTPException(
                    status.HTTP_503_SERVICE_UNAVAILABLE, "The database is not reachable."
                ) from error
            request.app.state.readyz_cache = (now, True)
        return Health(status="ok")


def create_app(settings: Settings | None = None, service: AnswerService | None = None) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        logs.configure(settings.log_level)
        if not settings.api_tokens:
            log.warning("no_api_tokens", hint="every request will be refused; see `answers token`")
        if service is None:
            with ExitStack() as stack:  # closes the pool and the clients
                pool = stack.enter_context(open_pool(settings.database_url))
                app.state.pool = pool
                app.state.service = build_service(settings, pool, stack=stack)
                yield
        else:
            app.state.pool = getattr(service, "_pool", None)
            app.state.service = service
            yield

    app = FastAPI(
        title="Answers you can audit",
        description="Questions about the company, answered from SQL or from documents, always with a source.",
        version="1",
        lifespan=lifespan,
        docs_url="/docs" if settings.enable_docs else None,
        redoc_url="/redoc" if settings.enable_docs else None,
        openapi_url="/openapi.json" if settings.enable_docs else None,
    )
    app.state.settings = settings
    app.state.pool = None
    app.state.readyz_lock = threading.Lock()
    app.state.readyz_cache = None
    app.state.ask_slots = threading.BoundedSemaphore(MAX_IN_FLIGHT_ASKS)

    # Added inner-to-outer: request ID -> security headers -> error shield -> body size checks.
    app.add_middleware(_BodySizeLimitMiddleware, max_bytes=MAX_BODY_BYTES)
    app.add_middleware(_ErrorShieldMiddleware)
    app.add_middleware(_SecurityHeadersMiddleware, enable_docs=settings.enable_docs)
    app.add_middleware(_RequestIDMiddleware)
    _add_error_handlers(app)
    _add_routes(app)
    return app
