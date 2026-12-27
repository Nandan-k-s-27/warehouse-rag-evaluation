"""What the rest of the code expects from an embedding model and from a reranker."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol


class ModelError(Exception):
    """An embedding or reranking service failed. The request can be tried again."""


@dataclass(frozen=True)
class Embedded:
    vectors: list[list[float]]
    tokens: int = 0


@dataclass(frozen=True)
class Scored:
    scores: list[float]  # one for each text, in the order given
    tokens: int = 0


class Embedder(Protocol):
    model: str
    family: str  # vectors can be compared only inside a family

    def embed_documents(self, texts: Sequence[str]) -> Embedded: ...

    def embed_query(self, text: str) -> Embedded: ...


class Reranker(Protocol):
    model: str

    def score(self, question: str, texts: Sequence[str]) -> Scored: ...


FAMILIES = {
    "voyage-4-large": "voyage-4",
    "voyage-4": "voyage-4",
    "voyage-4-lite": "voyage-4",
    "voyage-4-nano-q4": "voyage-4",
}


def family_of(model: str) -> str:
    """Models that share a vector space share a family. An unknown model is a family of its own."""
    return FAMILIES.get(model, model)
