"""The types that the parts of the system exchange."""

from dataclasses import dataclass, field
from datetime import date
from typing import Any, Literal

Status = Literal[
    "answered",  # shown with at least one source
    "not_found",  # the sources do not contain the answer
    "unsupported",  # the model wrote text without a citation, so it is not shown
    "refused",  # a safety check declined the request
    "truncated",  # the reply hit the output limit
    "blocked",  # the output check found personal data
]
Mode = Literal["words", "vectors", "hybrid"]


@dataclass(frozen=True)
class User:
    name: str
    roles: frozenset[str]


@dataclass(frozen=True)
class Document:
    source_id: str
    title: str
    owner: str
    allowed_roles: tuple[str, ...]
    valid_from: date
    valid_to: date | None
    body: str


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    source_id: str
    title: str
    body: str

    @property
    def text(self) -> str:
        """What the models read: the title always comes first."""
        return f"{self.title}\n{self.body}"


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


@dataclass(frozen=True)
class Citation:
    chunk_id: str
    title: str
    quote: str


@dataclass(frozen=True)
class Answer:
    status: Status
    text: str
    citations: tuple[Citation, ...] = ()
    model: str = "none"  # the model that served the request, which can be a fallback
    fallback_used: bool = False
    usage: dict[str, Any] = field(default_factory=dict)
    cost_usd: float = 0.0
