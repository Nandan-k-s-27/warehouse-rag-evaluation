"""Settings. Every value can be set with an environment variable that starts with ANSWERS_."""

import logging
import re
from collections.abc import Iterator
from datetime import date, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal, Self
from urllib.parse import urlsplit, urlunsplit
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

DIMENSIONS = 1024  # Must match vector(1024) in src/answers/db/migrations/001_chunks.sql.
DEFAULT_EXTRACTIVE_THRESHOLD = 1.65

ROLE_PATTERN = re.compile(r"[a-z][a-z_]*", re.ASCII)
TOKEN_HASH_PATTERN = re.compile(r"[0-9a-f]{64}", re.ASCII)
LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


_PASSWORD_PARAM_RE = re.compile(
    r"(?i)((?:^|[?&;\s])password=)(?:'(?:[^'\\]|\\.)*'|\"(?:[^\"\\]|\\.)*\"|[^\s&;#]*)"
)


def _mask_url(url: str) -> str:
    try:
        parsed = urlsplit(url)
    except ValueError:
        return "***"
    if parsed.password is not None:
        userinfo, _, hostinfo = parsed.netloc.rpartition("@")
        user, _, _ = userinfo.partition(":")
        netloc = f"{user}:***@{hostinfo}"
        url = urlunsplit((parsed.scheme, netloc, parsed.path, parsed.query, parsed.fragment))
    return _PASSWORD_PARAM_RE.sub(r"\1***", url)


class TokenEntry(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    user: str
    roles: tuple[str, ...]

    @model_validator(mode="before")
    @classmethod
    def _known_names(cls, value: Any) -> Any:
        # The error for an extra field would name it, and it could be a secret typed in the wrong place.
        if isinstance(value, dict) and not value.keys() <= cls.model_fields.keys():
            raise ValueError("a token entry has only 'user' and 'roles'")
        return value

    @field_validator("user")
    @classmethod
    def _non_empty_user(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("token user must not be empty")
        return stripped

    @field_validator("roles")
    @classmethod
    def _valid_roles(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if not value:
            raise ValueError("token roles must not be empty")
        for role in value:
            if not ROLE_PATTERN.fullmatch(role):
                raise ValueError("invalid role name")
        return value


class Settings(BaseSettings):
    # A setting can hold a key or a token, so an error never repeats what was typed.
    model_config = SettingsConfigDict(
        env_prefix="ANSWERS_",
        env_file=".env",
        extra="ignore",
        hide_input_in_errors=True,
    )

    # The app signs in with a role that can read and write its own log, and nothing else.
    database_url: str = "postgresql://answers_app:answers_app@localhost:5440/answers"
    # Used only by the commands `migrate`, `load-gold`, `ingest`, `setup` and `publish-azure`.
    admin_database_url: str = "postgresql://postgres:postgres@localhost:5440/answers"
    app_password: SecretStr = SecretStr("answers_app")

    corpus_dir: Path = Path("corpus/documents")
    model_dir: Path = Path(".models")
    stored_scores: Path = Path("evaluation/stored/model_outputs.npz")

    search_backend: Literal["postgres", "azure"] = "postgres"
    embeddings: Literal["local", "voyage", "stored"] = "local"
    reranker: Literal["local", "voyage", "stored"] = "local"
    local_reranker: Literal["gte-reranker-modernbert-base-int8", "ms-marco-MiniLM-L6-v2-quint8"] = (
        "gte-reranker-modernbert-base-int8"
    )
    rerank_enabled: bool = True
    router: Literal["local", "claude"] = "local"
    answerer: Literal["extractive", "claude"] = "extractive"

    answer_model: str = "claude-opus-5-6"
    router_model: str | None = None
    answer_effort: Literal["low", "medium", "high"] = "low"
    judge_model: str = "claude-sonnet-5-6"
    max_output_tokens: int = Field(default=4000, ge=256, le=16000)

    voyage_api_key: SecretStr | None = None
    voyage_embedding_model: str = "voyage-4-lite"
    voyage_rerank_model: str = "rerank-3-lite"

    azure_search_endpoint: str | None = None
    azure_search_index: str = "answers-chunks"
    azure_search_api_key: SecretStr | None = None  # leave empty to sign in with Microsoft Entra ID

    # Rows that each of the two searches gives to the merge. Keep it small next to the number of chunks: if both
    # lists hold half of the corpus, a chunk that is poor in both beats one that is first in only one of them.
    search_depth: int = Field(default=10, ge=1, le=200)
    candidates: int = Field(default=10, ge=1, le=100)
    context_chunks: int = Field(default=5, ge=1, le=20)
    chunk_tokens: int = Field(default=400, ge=50, le=2000)
    # The extractive answerer declines below this score. Tuned on the development questions only.
    extractive_threshold: float = Field(default=DEFAULT_EXTRACTIVE_THRESHOLD, allow_inf_nan=False)
    # The local router accepts a metric by meaning above this similarity. Tuned the same way.
    metric_similarity: float = Field(default=0.30, ge=-1.0, le=1.0, allow_inf_nan=False)

    max_question_chars: int = Field(default=500, ge=1, le=4000)
    requests_per_minute: int = Field(default=30, ge=1, le=10000)
    daily_spend_limit_usd: float = Field(default=5.0, ge=0, allow_inf_nan=False)

    # "Today" for questions such as "last quarter", and the timezone for day boundaries.
    as_of: date | None = None
    business_tz: str = "Asia/Kolkata"
    enable_docs: bool = True
    # JSON: {"<sha256 of the token>": {"user": "...", "roles": ["staff"]}}
    api_tokens: dict[str, TokenEntry] = Field(default_factory=dict)
    mcp_roles: list[str] = Field(default_factory=lambda: ["staff"])
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    # Docker Compose passes a line such as NAME= on as an empty value. Only for these two does that mean unset:
    # an empty password, for one, must stay empty, so that `migrate` refuses it and does not set the default.
    @model_validator(mode="before")
    @classmethod
    def _empty_as_unset(cls, data: Any) -> Any:
        if isinstance(data, dict):
            for name in ("extractive_threshold", "azure_search_endpoint"):
                if data.get(name) == "":
                    del data[name]
        return data

    @field_validator("business_tz")
    @classmethod
    def _valid_timezone(cls, value: str) -> str:
        try:
            ZoneInfo(value)
        except (ZoneInfoNotFoundError, ValueError) as error:
            raise ValueError("unknown timezone") from error
        return value

    @field_validator("azure_search_endpoint")
    @classmethod
    def _valid_azure_endpoint(cls, value: str | None) -> str | None:
        if value is None:
            return None
        parsed = urlsplit(value)
        if parsed.scheme == "https" and parsed.hostname:
            return value
        if parsed.scheme == "http" and parsed.hostname in LOOPBACK_HOSTS:
            return value
        raise ValueError("azure_search_endpoint must use https:// (http:// is allowed only for loopback)")

    # Before the entries are checked: their errors name the key, which could be a token typed by mistake.
    @field_validator("api_tokens", mode="before")
    @classmethod
    def _valid_token_keys(cls, value: Any) -> Any:
        for digest in value if isinstance(value, dict) else ():
            if not TOKEN_HASH_PATTERN.fullmatch(str(digest)):
                raise ValueError("api_tokens keys must be 64 lowercase hexadecimal SHA-256 characters")
        return value

    @field_validator("mcp_roles")
    @classmethod
    def _valid_mcp_roles(cls, value: list[str]) -> list[str]:
        if not value:
            logging.getLogger(__name__).warning("mcp_roles is empty; the MCP server will expose no metrics")
        for role in value:
            if not ROLE_PATTERN.fullmatch(role):
                raise ValueError("invalid role name")
        return value

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.context_chunks > self.candidates:
            raise ValueError("context_chunks must be <= candidates")
        if self.answerer == "extractive" and not self.rerank_enabled:
            raise ValueError("rerank_enabled must be True when answerer is 'extractive'")
        return self

    def __repr_args__(self) -> Iterator[tuple[str | None, Any]]:
        for name, value in super().__repr_args__():
            if name in {"database_url", "admin_database_url"} and isinstance(value, str):
                yield name, _mask_url(value)
            else:
                yield name, value

    def tz(self) -> ZoneInfo:
        return ZoneInfo(self.business_tz)

    def today(self) -> date:
        return self.as_of or datetime.now(self.tz()).date()


@lru_cache
def get_settings() -> Settings:
    return Settings()
