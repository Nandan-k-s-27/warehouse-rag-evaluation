"""Write the model outputs that CI needs into one file, so that CI runs no model.

`uv run python -m evaluation.store` computes only what is missing. Run it after a change to the documents, the
questions, the metrics or the chunk size, and commit the file.
"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from rich.console import Console
from rich.progress import track

from answers.config import get_settings
from answers.ingest import chunk_document, load_documents
from answers.metrics import CATALOG
from answers.models.local import LocalEmbedder, LocalReranker
from answers.models.stored import StoredOutputs, key
from evaluation.questions import load_questions


def main() -> None:
    settings = get_settings()
    path: Path = settings.stored_scores
    embedder = LocalEmbedder(settings.model_dir)
    reranker = LocalReranker(settings.model_dir, settings.local_reranker)
    old = StoredOutputs(path) if path.exists() else None

    chunks = [
        chunk
        for doc in load_documents(settings.corpus_dir)
        for chunk in chunk_document(doc, settings.chunk_tokens)
    ]
    questions = load_questions("dev")
    documents = [chunk.text for chunk in chunks] + [metric.summary for metric in CATALOG.values()]

    known = old.vectors if old and old.embedding_model == embedder.model else {}
    vectors: dict[str, Any] = {}
    for kind, texts in (("document", documents), ("query", [question.question for question in questions])):
        embed = embedder.embed_documents if kind == "document" else lambda batch: embedder.embed_query(batch[0])
        for text in track(texts, f"Embedding: {kind}"):
            name = key(kind, text)
            vectors[name] = known[name] if name in known else np.array(embed([text]).vectors[0], dtype=np.float32)

    known_scores = old.scores if old and old.reranker_model == reranker.model else {}
    pairs = [(q.question, chunk.text) for q in questions if q.type == "document" for chunk in chunks]

    def score(pair: tuple[str, str]) -> float:
        name = key("score", *pair)
        return known_scores[name] if name in known_scores else reranker.score(pair[0], [pair[1]]).scores[0]

    with ThreadPoolExecutor(2) as workers:  # the model already uses several cores
        values = list(track(workers.map(score, pairs), "Reranking", total=len(pairs)))
    scores = {key("score", *pair): value for pair, value in zip(pairs, values, strict=True)}

    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        embedding_model=embedder.model,
        reranker_model=reranker.model,
        vector_keys=np.array(list(vectors)),
        vectors=np.array(list(vectors.values()), dtype=np.float16),  # half precision does not change the ranking
        score_keys=np.array(list(scores)),
        scores=np.array(list(scores.values()), dtype=np.float32),
    )
    size = path.stat().st_size / 1024
    Console().print(f"{len(vectors)} vectors and {len(scores)} scores in {path} ({size:.0f} KiB)")


if __name__ == "__main__":
    main()
