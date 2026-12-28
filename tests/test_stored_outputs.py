"""CI scores retrieval with stored model outputs. This proves that the local models still give those outputs.

Without it, a change in how a text is prepared for a model would pass every check.
"""

import os

import numpy as np
import pytest

from answers.config import get_settings
from answers.ingest import chunk_document, load_documents
from answers.models.local import LocalEmbedder, LocalReranker
from answers.models.stored import StoredOutputs, key
from evaluation.questions import load_questions

pytestmark = [
    pytest.mark.models,
    pytest.mark.skipif(not os.environ.get("ANSWERS_CHECK_MODELS"), reason="set ANSWERS_CHECK_MODELS=1"),
]


def test_the_local_models_give_the_stored_outputs() -> None:
    settings = get_settings()
    stored = StoredOutputs(settings.stored_scores)
    embedder = LocalEmbedder(settings.model_dir)
    reranker = LocalReranker(settings.model_dir, settings.local_reranker)
    chunks = [c for d in load_documents(settings.corpus_dir) for c in chunk_document(d, settings.chunk_tokens)]
    questions = [q for q in load_questions("dev") if q.type == "document"][:3]

    for question in questions:
        for kind, text, vector in (
            ("query", question.question, embedder.embed_query(question.question).vectors[0]),
            ("document", chunks[0].text, embedder.embed_documents([chunks[0].text]).vectors[0]),
        ):
            expected = stored.vectors[key(kind, text)].astype(np.float32)
            now = np.asarray(vector, dtype=np.float32)
            cosine = float(now @ expected / (np.linalg.norm(now) * np.linalg.norm(expected)))
            assert cosine > 0.999
        texts = [chunk.text for chunk in chunks[:3]]
        scores = reranker.score(question.question, texts).scores
        for text, score in zip(texts, scores, strict=True):
            # The int8 model differs by about 0.06 between processors. A change in how text is prepared, such as
            # a dropped title, moves some scores by 0.7 or more.
            assert score == pytest.approx(stored.scores[key("score", question.question, text)], abs=0.25)
