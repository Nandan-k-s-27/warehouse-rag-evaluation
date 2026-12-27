"""The file that CI uses instead of the models must hold what the models really say."""

import numpy as np
import pytest

from answers.config import Settings
from answers.models.local import LocalEmbedder, LocalReranker
from answers.models.stored import StoredEmbedder, StoredOutputs, StoredReranker
from evaluation.questions import load_questions
from tests.conftest import ROOT

MODELS = ROOT / ".models"
pytestmark = pytest.mark.skipif(not MODELS.exists(), reason="the models are not downloaded: run `answers setup`")
QUESTION = load_questions("dev")[0].question


def test_stored_embeddings_match_the_model(stored: StoredOutputs) -> None:
    embedder = LocalEmbedder(MODELS)
    assert embedder.model == stored.embedding_model
    now = np.array(embedder.embed_query(QUESTION).vectors[0])
    before = np.array(StoredEmbedder(stored).embed_query(QUESTION).vectors[0])
    assert now @ before == pytest.approx(1, abs=1e-3)


def test_stored_scores_match_the_model(stored: StoredOutputs) -> None:
    from answers.ingest import chunk_document, load_documents

    settings = Settings(_env_file=None)
    reranker = LocalReranker(MODELS, settings.local_reranker)
    assert reranker.model == stored.reranker_model
    documents = load_documents(ROOT / "corpus/documents")[:3]
    texts = [chunk.text for document in documents for chunk in chunk_document(document, settings.chunk_tokens)]
    now = reranker.score(QUESTION, texts).scores
    assert now == pytest.approx(StoredReranker(stored).score(QUESTION, texts).scores, abs=0.05)
