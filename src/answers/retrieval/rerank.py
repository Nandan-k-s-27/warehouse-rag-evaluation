"""Read the best candidates again, together with the question, and keep the best few."""

import math
from dataclasses import dataclass

from answers.domain import Hit
from answers.models.base import ModelError, Reranker


@dataclass(frozen=True)
class Reranked:
    hits: list[Hit]
    tokens: int


def rerank(reranker: Reranker, question: str, hits: list[Hit], keep: int) -> Reranked:
    if not hits or keep <= 0:
        return Reranked([], 0)
    scored = reranker.score(question, [hit.chunk.text for hit in hits])
    if len(scored.scores) != len(hits):
        raise ModelError("reranker returned the wrong number of scores")
    if not all(math.isfinite(score) for score in scored.scores):
        raise ModelError("reranker returned a non-finite score")
    order = sorted(range(len(hits)), key=lambda i: (-scored.scores[i], i))
    return Reranked([Hit(hits[i].chunk, scored.scores[i]) for i in order[:keep]], scored.tokens)
