"""Score the system.

`uv run python -m evaluation.run` answers all 50 questions with every version, writes one folder, and compares it
with the run before. While you work on something, use `--split dev`: the held-out questions are for the end.
"""

import argparse
import hashlib
import json
import math
import platform
import re
import subprocess
import sys
import threading
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, CancelledError, Future, ThreadPoolExecutor, wait
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TextIO

import anthropic
import psycopg
from psycopg_pool import ConnectionPool, PoolTimeout
from rich.console import Console

from answers import logs
from answers.claude import ClaudeError, build_client
from answers.config import Settings, get_settings
from answers.costs import PRICES_CHECKED_ON
from answers.db import open_pool
from answers.domain import User
from answers.factory import build_service
from answers.guards import InputRejected
from answers.limits import LimitReached
from answers.models.base import ModelError
from answers.retrieval.search import SearchError
from answers.service import AnswerService, Outcome, Pipeline
from evaluation.compare import RESULTS, load_run, previous_run, print_comparison
from evaluation.judging import judge
from evaluation.questions import AS_OF, Question, fingerprint, load_questions
from evaluation.report import RELEASE, VERSIONS, markdown_tables, summarise, version_name
from evaluation.scoring import score

console = Console()
LABEL_PATTERN = re.compile(r"[a-zA-Z0-9._-]+")
ROOT = Path(__file__).resolve().parent.parent


class BudgetSpent(Exception):
    """The run reached its own spending limit."""


def validate_label(label: str) -> str:
    if not LABEL_PATTERN.fullmatch(label) or label in {".", ".."} or label.endswith("."):
        raise ValueError("label may contain only letters, digits, '.', '_' and '-' (and not end with '.')")
    return label


def reserve_run_folder(results_dir: Path, label: str) -> Path:
    validate_label(label)
    root = results_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    stamp = f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}_{label}"
    for index in range(1, 1000):
        name = stamp if index == 1 else f"{stamp}-{index}"
        candidate = (root / name).resolve()
        if not candidate.is_relative_to(root):
            raise ValueError("resolved run folder escapes results directory")
        try:
            candidate.mkdir(exist_ok=False)
            return candidate
        except FileExistsError:
            continue
    raise RuntimeError(f"could not reserve a unique run folder for label {label!r}")


def pipeline_for(version: str, question: Question) -> Pipeline:
    match version:
        case "no_retrieval":
            return Pipeline(context="none")
        case "sources_given":
            return Pipeline(context="given", given_sources=tuple(question.expected_sources))
        case "hybrid_rerank":
            return Pipeline()
        case "words" | "vectors" | "hybrid":
            return Pipeline(mode=version, rerank=False)
    raise ValueError(version)


def to_row(question: Question, version: str, outcome: Outcome) -> dict[str, Any]:
    result = score(question, outcome, searches=version not in ("no_retrieval", "sources_given"))
    return {
        "question_id": question.id,
        "version": version,
        "split": question.split,
        "type": question.type,
        "behaviour": question.behaviour,
        **asdict(result),
        "status": outcome.status,
        "route": outcome.route,
        "text": outcome.text,
        "citations": [asdict(citation) for citation in outcome.citations],
        "metric": (
            {**outcome.metric.request.model_dump(mode="json"), "value": str(outcome.metric.value)}
            if outcome.metric
            else None
        ),
        "retrieved": [[hit.chunk.chunk_id, round(hit.score, 5)] for hit in outcome.retrieved],
        "context": [chunk.chunk_id for chunk in outcome.context],
        "model": outcome.model,
        "fallback_used": outcome.fallback_used,
        "usage": outcome.usage,
        "cost_usd": outcome.cost_usd,
        "latency_ms": outcome.latency_ms,
    }


class Runner:
    def __init__(
        self, service: AnswerService, client: anthropic.Anthropic | None, judge_model: str, max_usd: float
    ) -> None:
        self._service = service
        self._client = client  # None: no judge
        self._judge_model = judge_model
        self._max_usd = max_usd
        self._lock = threading.Lock()
        self.spent = 0.0

    def budget_reached(self) -> bool:
        with self._lock:
            return self.spent >= self._max_usd

    def budget_message(self) -> str:
        with self._lock:
            return f"spent USD {self.spent:.2f} of {self._max_usd:.2f}"

    def _add_spend(self, amount: float) -> float:
        with self._lock:
            self.spent += amount
            return self.spent

    def one(self, version: str, question: Question) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        """A row, or an error. An outage must never look like a wrong answer."""
        if self.budget_reached():
            raise BudgetSpent(self.budget_message())
        user = User("evaluation", frozenset(question.roles))
        try:
            outcome = self._service.ask(
                question.question, user, AS_OF, pipeline_for(version, question), question_id=question.id
            )
        except LimitReached as error:  # the daily limit of the app; keep what is already paid for
            raise BudgetSpent(str(error)) from error
        except (ClaudeError, ModelError, InputRejected, SearchError, psycopg.Error, PoolTimeout) as error:
            kind = type(error).__name__
            return None, {
                "question_id": question.id,
                "version": version,
                "split": question.split,
                "error": kind,
                "detail": str(error),
            }
        # Account for the answer before deciding whether to spend more on judging.
        total_spent = self._add_spend(outcome.cost_usd)
        row = to_row(question, version, outcome)
        judgeable = question.behaviour == "answer" and question.type in ("document", "hostile")
        if self._client and outcome.status == "answered" and judgeable:
            if total_spent >= self._max_usd:  # not graded is not wrong
                row["judgement"] = {
                    "verdict": None,
                    "model": self._judge_model,
                    "cost_usd": 0.0,
                    "problem": "budget",
                }
                return row, None
            sources = "\n\n".join(chunk.text for chunk in outcome.context) or "(none)"
            graded = judge(
                self._client, self._judge_model, question.question, question.reference, outcome.text, sources
            )
            row["judgement"] = {
                **asdict(graded),
                "verdict": graded.verdict.model_dump() if graded.verdict else None,
            }
            self._add_spend(graded.cost_usd)
        return row, None


def commit() -> str:
    try:
        command = ["git", "rev-parse", "--short", "HEAD"]
        done = subprocess.run(command, capture_output=True, text=True, check=True, timeout=10)  # noqa: S603
        return done.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "not in git"


def tree_hash(root: Path = ROOT) -> str:
    """Deterministic source and lockfile digest for runs outside git."""
    candidates: list[Path] = []
    for folder in ("src", "gold"):
        base = root / folder
        if base.is_dir():
            candidates.extend(
                path for path in base.rglob("*") if path.is_file() and "__pycache__" not in path.parts
            )
    eval_dir = root / "evaluation"
    if eval_dir.is_dir():
        candidates.extend(path for path in eval_dir.glob("*.py") if path.is_file())
    for relative in ("corpus/generate.py", "pyproject.toml", "uv.lock"):
        path = root / relative
        if path.is_file():
            candidates.append(path)
    digest = hashlib.sha256()
    for path in sorted(set(candidates), key=lambda item: item.relative_to(root).as_posix()):
        if path.suffix == ".pyc":
            continue
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def describe_index(
    settings: Settings, pool: ConnectionPool[psycopg.Connection[Any]] | None = None
) -> dict[str, Any]:
    if settings.search_backend == "azure":
        return {"backend": "azure", "index": settings.azure_search_index}
    query = (
        "SELECT count(*), count(DISTINCT source_id), min(embedding_model), "
        "left(encode(sha256(string_agg(content_hash, '' ORDER BY chunk_id)::bytea), 'hex'), 12) FROM rag.chunk"
    )
    if pool is not None:
        with pool.connection() as connection:
            row = connection.execute(query).fetchone()
    else:
        with psycopg.connect(settings.database_url) as connection:
            row = connection.execute(query).fetchone()
    chunks, documents, model, digest = row or (0, 0, None, None)
    return {
        "backend": "postgres",
        "chunks": chunks,
        "documents": documents,
        "embedding_model": model,
        "fingerprint": digest,
    }


def run_info(
    settings: Settings,
    questions: list[Question],
    arguments: argparse.Namespace,
    pool: ConnectionPool[psycopg.Connection[Any]] | None = None,
) -> dict[str, Any]:
    kept = {
        "search_backend", "embeddings", "reranker", "rerank_enabled", "local_reranker", "router", "answerer",
        "search_depth", "candidates", "context_chunks", "chunk_tokens", "extractive_threshold",
        "metric_similarity", "voyage_embedding_model", "voyage_rerank_model", "azure_search_index",
        "max_output_tokens",
    }  # fmt: skip
    if "router_model" in type(settings).model_fields:
        kept.add("router_model")
    router_model = (settings.router_model or settings.answer_model) if settings.router == "claude" else "local"
    return {
        "started_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "label": arguments.label,
        "note": arguments.note,
        "commit": commit(),
        "tree_hash": tree_hash(),
        "split": arguments.split,
        "questions": fingerprint(questions),
        "question_count": len(questions),
        "as_of": AS_OF.isoformat(),
        "index": describe_index(settings, pool),
        "settings": settings.model_dump(include=kept, mode="json"),
        "answer_model": settings.answer_model if settings.answerer == "claude" else "extractive",
        "answer_effort": settings.answer_effort if settings.answerer == "claude" else None,
        "router_model": router_model,
        "judge_model": settings.judge_model if arguments.judge else None,
        "prices_checked_on": PRICES_CHECKED_ON,
        "machine": f"{platform.system()} {platform.machine()}, Python {platform.python_version()}",
    }


def write_lines(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8", newline="\n"
    )


def _append_line(stream: TextIO, lock: threading.Lock, row: dict[str, Any]) -> None:
    with lock:
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        stream.flush()


def parse_arguments(settings: Settings) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=["dev", "heldout", "all"], default="all")
    parser.add_argument("--versions", nargs="+", choices=VERSIONS, default=list(VERSIONS))
    parser.add_argument("--label", default="run", help="short name for the folder")
    parser.add_argument("--note", default="", help="what changed since the last run; change one thing at a time")
    parser.add_argument("--judge", action="store_true", help="grade with Claude; costs money")
    parser.add_argument("--max-usd", type=float, default=5.0, help="stop when the run has cost this much")
    parser.add_argument("--workers", type=int, default=1, help="use more only when the models are hosted")
    parser.add_argument("--results", type=Path, default=RESULTS)
    arguments = parser.parse_args()
    try:
        validate_label(arguments.label)
    except ValueError as error:
        parser.error(f"--label: {error}")
    if arguments.workers < 1:
        parser.error("--workers must be at least 1")
    if not (math.isfinite(arguments.max_usd) and arguments.max_usd > 0):
        parser.error("--max-usd must be a positive finite number")
    if settings.answerer == "extractive" and "no_retrieval" in arguments.versions:
        arguments.versions.remove("no_retrieval")
        console.print("Leaving out 'no retrieval': the extractive answerer has nothing to quote without sources.")
    if not arguments.versions:
        parser.error("no version left to run")
    return arguments


def _record_pair(
    row: dict[str, Any] | None,
    error: dict[str, Any] | None,
    rows: list[dict[str, Any]],
    errors: list[dict[str, Any]],
    on_row: Callable[[dict[str, Any]], None] | None,
    on_error: Callable[[dict[str, Any]], None] | None,
) -> None:
    if row is not None:
        rows.append(row)
        if on_row is not None:
            on_row(row)
    if error is not None:
        errors.append(error)
        if on_error is not None:
            on_error(error)


def execute(
    runner: Runner,
    versions: list[str],
    questions: list[Question],
    workers: int,
    progress: Callable[[str], None],
    *,
    on_row: Callable[[dict[str, Any]], None] | None = None,
    on_error: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
    rows: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    stop_event = threading.Event()
    stopped = ""

    for version in versions:
        if stop_event.is_set():
            break
        pending = iter(questions)
        in_flight: set[Future[tuple[dict[str, Any] | None, dict[str, Any] | None]]] = set()
        with ThreadPoolExecutor(workers) as pool:

            def submit_available(
                pool: ThreadPoolExecutor = pool,
                version: str = version,
                pending: Any = pending,
                in_flight: set[Future[tuple[dict[str, Any] | None, dict[str, Any] | None]]] = in_flight,
            ) -> None:
                nonlocal stopped
                while not stop_event.is_set() and len(in_flight) < workers:
                    if runner.budget_reached():
                        stop_event.set()
                        stopped = stopped or runner.budget_message()
                        return
                    try:
                        question = next(pending)
                    except StopIteration:
                        return
                    in_flight.add(pool.submit(runner.one, version, question))

            submit_available()
            while in_flight:
                done, in_flight = wait(in_flight, return_when=FIRST_COMPLETED)
                for future in done:
                    try:
                        row, error = future.result()
                    except (BudgetSpent, CancelledError) as stop:
                        if isinstance(stop, BudgetSpent):
                            stop_event.set()
                            stopped = stopped or str(stop)
                            for other in in_flight:
                                other.cancel()
                        continue
                    _record_pair(row, error, rows, errors, on_row, on_error)
                    if row and (row.get("judgement") or {}).get("problem") == "budget":
                        stop_event.set()  # also when no question is left that could notice the budget
                        stopped = stopped or runner.budget_message()
                if not stop_event.is_set():
                    submit_available(in_flight=in_flight)
        if not stop_event.is_set():
            progress(version)
    return rows, errors, stopped


def main() -> int:
    base = get_settings()
    logs.configure("ERROR")
    arguments = parse_arguments(base)
    # The runner has its own budget, and must not be slowed down by the limit for people.
    settings = base.model_copy(update={"requests_per_minute": 1_000_000})
    questions = load_questions(arguments.split)
    needs_claude = arguments.judge or "claude" in (settings.answerer, settings.router)
    try:
        client = build_client() if needs_claude else None
    except ClaudeError as error:
        console.print(f"Cannot start: {error}", style="bold red", markup=False)
        return 1

    try:
        folder = reserve_run_folder(arguments.results, arguments.label)
    except (OSError, ValueError) as error:
        console.print(f"Cannot start: {error}", style="bold red", markup=False)
        return 1

    file_lock = threading.Lock()
    answers_path = folder / "answers.jsonl"
    errors_path = folder / "errors.jsonl"
    with (
        open_pool(settings.database_url) as pool,
        answers_path.open("a", encoding="utf-8", newline="\n") as answers_file,
        errors_path.open("a", encoding="utf-8", newline="\n") as errors_file,
    ):
        info = run_info(settings, questions, arguments, pool)
        (folder / "run.json").write_text(
            json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
        )
        service = build_service(settings, pool, client)
        # Skip service.ask("warm up the models") so eval never spends on Claude or logs question_id="-".
        runner = Runner(service, client if arguments.judge else None, settings.judge_model, arguments.max_usd)
        rows, errors, stopped = execute(
            runner,
            arguments.versions,
            questions,
            arguments.workers,
            lambda name: console.print(f"done: {version_name(name, settings.rerank_enabled)}"),
            on_row=lambda row: _append_line(answers_file, file_lock, row),
            on_error=lambda error: _append_line(errors_file, file_lock, error),
        )
    summary = summarise(rows, errors, judge_enabled=arguments.judge)
    info |= {"cost_usd": round(runner.spent, 4), "stopped_early": stopped}

    tables = markdown_tables(summary, rerank_enabled=settings.rerank_enabled)
    (folder / "summary.md").write_text(tables + "\n", encoding="utf-8", newline="\n")
    (folder / "run.json").write_text(
        json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )
    (folder / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )

    console.print(tables, markup=False, highlight=False, soft_wrap=True)
    console.print(
        f"\n{folder}\n{len(rows)} answers, {len(errors)} errors, USD {runner.spent:.4f}\n", soft_wrap=True
    )
    compare_version = RELEASE if RELEASE in arguments.versions else arguments.versions[0]
    if before := previous_run(folder, compare_version):
        print_comparison(console, load_run(before), load_run(folder), compare_version)
    else:
        console.print("No earlier run with these questions, so there is nothing to compare with yet.")
    if stopped:
        console.print(f"Stopped early: {stopped}. The run is not complete.", style="bold red")
    return 1 if stopped or errors else 0


if __name__ == "__main__":
    sys.exit(main())
