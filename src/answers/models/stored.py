"""Model outputs from a file, so that CI can measure retrieval without a model and without cost."""

import hashlib
import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from answers.config import DIMENSIONS
from answers.models.base import Embedded, ModelError, Scored, family_of


def key(*parts: str) -> str:
    return hashlib.sha256("\x1f".join(parts).encode()).hexdigest()[:24]


class StoredOutputs:
    """Read-only. `python -m evaluation.store` writes the file."""

    def __init__(self, path: Path) -> None:
        with np.load(path, allow_pickle=False) as data:
            self.embedding_model = str(data["embedding_model"])
            self.reranker_model = str(data["reranker_model"])
            vectors = data["vectors"].astype(np.float32)
            if vectors.ndim != 2 or not np.all(np.isfinite(vectors)):
                raise ModelError("stored embeddings must be a finite 2D array")
            raw_scores = data["scores"]
            if raw_scores.ndim != 1 or raw_scores.dtype.kind not in ("f", "i", "u"):
                raise ModelError("stored reranker scores must be a 1D numeric array")
            scores: list[float] = []
            for raw_score in raw_scores.tolist():
                if isinstance(raw_score, bool) or not isinstance(raw_score, (int, float)):
                    raise ModelError("stored reranker scores must be numeric")
                score = float(raw_score)
                if not math.isfinite(score):
                    raise ModelError("stored reranker scores contain non-finite values")
                scores.append(score)
            if vectors.shape[1] != DIMENSIONS:
                raise ModelError(f"stored embeddings must have {DIMENSIONS} dimensions, got {vectors.shape[1]}")
            if vectors.shape[0] > 0:
                norms = np.linalg.norm(vectors, axis=1, keepdims=True)
                if not np.all(np.isfinite(norms)):
                    raise ModelError("stored embedding norms are non-finite")
                vectors = vectors / np.maximum(norms, 1e-12)
                if not np.all(np.isfinite(vectors)):
                    raise ModelError("normalized stored embeddings are non-finite")
            self.vectors = dict(zip(data["vector_keys"].tolist(), vectors, strict=True))
            self.scores = dict(zip(data["score_keys"].tolist(), scores, strict=True))


def _missing(what: str) -> ModelError:
    return ModelError(
        f"no stored {what}: a document, a dev question, a metric or the chunk size changed. "
        "Retrying will not fix this; run `python -m evaluation.store`."
    )


class StoredEmbedder:
    def __init__(self, outputs: StoredOutputs) -> None:
        self.model = outputs.embedding_model
        self.family = family_of(self.model)
        self._vectors = outputs.vectors

    def _find(self, kind: str, text: str) -> list[float]:
        vector = self._vectors.get(key(kind, text))
        if vector is None:
            raise _missing("embedding")
        values = [float(value) for value in vector]
        if not all(math.isfinite(value) for value in values):
            raise ModelError("stored embedding contains non-finite values")
        return values

    def embed_documents(self, texts: Sequence[str]) -> Embedded:
        return Embedded([self._find("document", text) for text in texts])

    def embed_query(self, text: str) -> Embedded:
        return Embedded([self._find("query", text)])


class StoredReranker:
    def __init__(self, outputs: StoredOutputs) -> None:
        self.model = outputs.reranker_model
        self._scores = outputs.scores

    def score(self, question: str, texts: Sequence[str]) -> Scored:
        try:
            values = [float(self._scores[key("score", question, text)]) for text in texts]
        except KeyError:
            raise _missing("reranker score") from None
        if not all(math.isfinite(value) for value in values):
            raise ModelError("stored reranker score is non-finite")
        return Scored(values)
