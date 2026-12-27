"""The check that runs on every pull request: retrieval and metrics, with stored model outputs and no cost.

Only development questions are used. If every pull request printed the held-out result, people would tune on it.

`uv run python -m evaluation.gate` fails if a measure falls below `released.json`.
`uv run python -m evaluation.gate --release` writes the current measures into it.
"""

import argparse
import json
import sys
from functools import partial
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table

from answers.config import Settings, get_settings
from answers.db import open_pool
from answers.domain import Mode, User
from answers.factory import build_embedder, build_reranker, build_searcher
from answers.metrics import MetricError, run_metric
from answers.retrieval.rerank import rerank
from answers.routing import LocalRouter
from evaluation.metrics import hit_at_k, reciprocal_rank
from evaluation.questions import AS_OF, load_questions
from evaluation.scoring import TOP

RELEASED = Path(__file__).with_name("released.json")
MODES: tuple[tuple[str, Mode, bool], ...] = (
    ("words", "words", False),
    ("vectors", "vectors", False),
    ("hybrid", "hybrid", False),
    ("hybrid_rerank", "hybrid", True),
)


def measure(settings: Settings) -> dict[str, float]:
    # The gate always uses the local Postgres backend with stored model outputs.
    settings = settings.model_copy(update={"search_backend": "postgres"})
    questions = load_questions("dev")
    documents = [question for question in questions if question.type == "document"]
    metrics = [question for question in questions if question.metric]
    if not documents:
        raise ValueError("gate requires at least one document question")
    if not metrics:
        raise ValueError("gate requires at least one metric question")
    embedder, reranker = build_embedder(settings), build_reranker(settings)
    router = LocalRouter(embedder, settings.metric_similarity)
    result: dict[str, float] = {}
    with open_pool(settings.database_url) as pool:
        searcher = build_searcher(settings, pool, embedder.family)
        vectors = {question.id: embedder.embed_query(question.question).vectors[0] for question in questions}
        for name, mode, reranked in MODES:
            hits, ranks = 0, 0.0
            for question in documents:
                found = searcher.search(
                    question.question, vectors[question.id], question.roles, AS_OF, mode, settings.candidates
                )
                if reranked:
                    found = rerank(reranker, question.question, found, settings.candidates).hits
                sources = [hit.chunk.source_id for hit in found]
                hits += hit_at_k(sources, question.expected_sources, TOP)
                ranks += reciprocal_rank(sources, question.expected_sources)
            result[f"{name}.hit_at_5"] = hits / len(documents)
            result[f"{name}.mrr"] = round(ranks / len(documents), 4)

        exact, wrongly_routed = 0, 0
        for question in questions:
            route = router.route(question.question, AS_OF, partial(vectors.__getitem__, question.id))
            if question.metric:
                value = None
                if route.request:
                    try:
                        with pool.connection() as connection, connection.transaction():
                            connection.execute("SET TRANSACTION READ ONLY")
                            roles = User("gate", frozenset(question.roles)).roles
                            value = run_metric(connection, route.request, roles).value
                    except MetricError:
                        value = None
                same = route.request and route.request.model_dump() == question.metric.model_dump(
                    exclude={"value"}
                )
                exact += bool(same and value == question.metric.value)
            elif question.type == "document":
                wrongly_routed += route.kind != "document"
        result["metrics.exact"] = exact / len(metrics)
        result["routing.documents_kept"] = 1 - wrongly_routed / len(documents)
    return result


def failures(current: dict[str, float], released: dict[str, float]) -> list[str]:
    """A measure that disappeared counts as a failure."""
    return [name for name, value in released.items() if current.get(name, -1.0) < value - 1e-9]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--release", action="store_true")
    arguments = parser.parse_args()
    settings = get_settings().model_copy(
        update={"embeddings": "stored", "reranker": "stored", "search_backend": "postgres"}
    )
    current = measure(settings)
    if arguments.release:
        RELEASED.write_text(json.dumps(current, indent=2) + "\n", encoding="utf-8", newline="\n")
    released: dict[str, Any] = json.loads(RELEASED.read_text(encoding="utf-8"))
    failed = failures(current, released)
    table = Table("Measure", "Released", "Now", "")
    for name in released | current:
        table.add_row(
            name,
            f"{released.get(name, float('nan')):.3f}",
            f"{current.get(name, float('nan')):.3f}",
            "WORSE" if name in failed else "",
        )
    Console().print(table)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
