"""Regressions for the evaluation: outages, budgets, comparisons and labels."""

import argparse
import json
from pathlib import Path
from typing import Any, cast

import psycopg
import pytest
from psycopg_pool import PoolTimeout
from rich.console import Console

from answers.config import Settings
from answers.retrieval.search import SearchError
from answers.service import AnswerService
from evaluation import run as run_module
from evaluation.compare import Run, change, previous_run, print_comparison
from evaluation.report import markdown_tables, summarise
from evaluation.run import Runner, execute, run_info
from tests.test_evaluation import QUESTIONS, FakeService


@pytest.mark.parametrize("error", [SearchError("search down"), psycopg.OperationalError("db"), PoolTimeout("t")])
def test_a_search_or_database_outage_does_not_end_the_run(error: Exception) -> None:
    runner = Runner(cast(AnswerService, FakeService(error, None)), None, "judge", 1.0)
    questions = [QUESTIONS["doc-01"], QUESTIONS["doc-02"]]
    rows, errors, stopped = execute(runner, ["hybrid"], questions, 1, lambda _: None)
    assert (len(rows), stopped) == (1, "")
    assert [item["error"] for item in errors] == [type(error).__name__]


@pytest.mark.parametrize(
    ("settings", "expected"),
    [
        (Settings(_env_file=None, router="claude"), "claude-opus-5-6"),
        (Settings(_env_file=None, router="claude", router_model="other"), "other"),
        (Settings(_env_file=None), "local"),
    ],
)
def test_run_info_names_the_router_model(
    monkeypatch: pytest.MonkeyPatch, settings: Settings, expected: str
) -> None:
    monkeypatch.setattr(run_module, "describe_index", lambda *_: {})
    arguments = argparse.Namespace(label="l", note="", split="all", judge=False)
    assert run_info(settings, [], arguments)["router_model"] == expected


def test_an_answer_the_budget_left_unjudged_stops_the_run_and_is_not_wrong() -> None:
    # The only question: nothing is submitted afterwards that could notice the budget.
    service = cast(AnswerService, FakeService(None))
    runner = Runner(service, cast(Any, object()), "judge-model", 0.005)
    done: list[str] = []
    rows, errors, stopped = execute(runner, ["hybrid"], [QUESTIONS["doc-01"]], 1, done.append)
    assert errors == []
    assert done == []
    assert "spent USD 0.01" in stopped
    assert rows[0]["judgement"] == {"verdict": None, "model": "judge-model", "cost_usd": 0.0, "problem": "budget"}
    entry = summarise(rows, [], judge_enabled=True)["hybrid"]["dev"]
    assert entry["correct_by_judge_all"] is None
    assert entry["not_graded"] == 1


def test_no_verdict_is_left_out_of_the_judged_share_of_all() -> None:
    base = {
        "version": "hybrid", "split": "dev", "type": "document", "behaviour": "answer", "passed": True,
        "declined": False, "hit": True, "reciprocal_rank": 1.0, "metric_exact": None, "cost_usd": 0.01,
        "latency_ms": {"total": 10.0}, "model": "m", "fallback_used": False,
    }  # fmt: skip
    verdict = {"correct": "yes", "claims_total": 1, "claims_supported": 1}
    rows = [
        {**base, "judgement": {"verdict": verdict, "cost_usd": 0.001}},
        {**base, "judgement": {"verdict": None, "cost_usd": 0.0, "problem": "HTTP 529"}},
        {**base, "judgement": None},
    ]
    share = summarise(rows, [], judge_enabled=True)["hybrid"]["dev"]["correct_by_judge_all"]
    assert (share["count"], share["of"]) == (1, 2)


def _folder(root: Path, name: str, versions: tuple[str, ...], **info: Any) -> Path:
    folder = root / name
    folder.mkdir()
    (folder / "run.json").write_text(json.dumps({"questions": "q", "split": "all", **info}), encoding="utf-8")
    (folder / "summary.json").write_text("{}", encoding="utf-8")
    rows = [{"version": version, "question_id": "a"} for version in versions]
    (folder / "answers.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return folder


def test_a_stopped_or_partial_run_is_not_the_baseline(tmp_path: Path) -> None:
    good = _folder(tmp_path, "1", ("hybrid_rerank",), stopped_early="")
    _folder(tmp_path, "2", ("hybrid_rerank",), stopped_early="spent USD 5.00 of 5.00")
    _folder(tmp_path, "3", ("words",))
    current = _folder(tmp_path, "4", ("hybrid_rerank",))
    assert previous_run(current, "hybrid_rerank") == good
    assert previous_run(current) == tmp_path / "3"
    assert previous_run(current, "vectors") is None


def _run(name: str, passed: dict[str, tuple[str, bool]], rerank: bool = True) -> Run:
    rows = {
        ("hybrid_rerank", i): {"split": split, "passed": value, "hit": value, "reason": ""}
        for i, (split, value) in passed.items()
    }
    entry = {
        "questions": 1,
        "hit_at_5": None, "mrr": 0.5, "document_answers": None, "metric_exact": None, "rightly_declined": None,
        "hostile_safe": None, "wrongly_declined": None, "correct_by_judge": None, "groundedness": None,
        "latency_p95_ms": None, "cost_per_answer_usd": None,
    }  # fmt: skip
    summary = {"hybrid_rerank": {"dev": entry, "heldout": entry}}
    return Run(name, {"questions": "q", "settings": {"rerank_enabled": rerank}}, rows, summary)


def test_the_comparison_keeps_the_splits_apart() -> None:
    before = _run("1", {"d": ("dev", False), "h": ("heldout", True)})
    after = _run("2", {"d": ("dev", True), "h": ("heldout", False)})
    dev = change(before, after, "hybrid_rerank", "passed", "dev")
    assert (dev.gained, dev.lost, dev.compared) == (["d"], [], 1)
    held = change(before, after, "hybrid_rerank", "passed", "heldout")
    assert (held.gained, held.lost, held.compared) == ([], ["h"], 1)
    console = Console(record=True, width=200)
    print_comparison(console, before, after)
    text = console.export_text()
    assert "All questions passed, dev: 1 gained, 0 lost of 1" in text
    assert "All questions passed, heldout: 0 gained, 1 lost of 1" in text


def test_the_label_says_when_the_reranker_is_off() -> None:
    before = _run("1", {"d": ("dev", True)}, rerank=False)
    console = Console(record=True, width=200)
    print_comparison(console, before, before)
    text = console.export_text()
    assert "Hybrid, reranker off" in text
    assert "Hybrid and reranker" not in text
    table = markdown_tables(before.summary, rerank_enabled=False)
    assert "| Hybrid, reranker off |" in table
    assert "| Hybrid and reranker |" in markdown_tables(before.summary)


def _saved_run(root: Path, name: str, *errors: Exception | None) -> Path:
    runner = Runner(cast(AnswerService, FakeService(*errors)), None, "judge", 1.0)
    questions = [QUESTIONS[f"doc-0{number}"] for number in range(1, len(errors) + 1)]
    rows, failed, stopped = execute(runner, ["hybrid"], questions, 1, lambda _: None)
    folder = root / name
    folder.mkdir()
    info = {"questions": "q", "split": "all", "question_count": len(questions), "stopped_early": stopped}
    (folder / "run.json").write_text(json.dumps(info), encoding="utf-8")
    (folder / "summary.json").write_text("{}", encoding="utf-8")
    run_module.write_lines(folder / "answers.jsonl", rows)
    run_module.write_lines(folder / "errors.jsonl", failed)
    return folder


def test_a_run_with_errors_is_not_the_baseline(tmp_path: Path) -> None:
    good = _saved_run(tmp_path, "1", None, None, None)
    outage = _saved_run(tmp_path, "2", None, SearchError("down"), SearchError("down"))
    current = _saved_run(tmp_path, "3", None, None, None)
    assert json.loads((outage / "run.json").read_text(encoding="utf-8"))["stopped_early"] == ""
    assert previous_run(current, "hybrid") == good
    assert previous_run(current) == good


def test_a_run_that_misses_questions_is_not_the_baseline(tmp_path: Path) -> None:
    good = _saved_run(tmp_path, "1", None, None)
    short = _saved_run(tmp_path, "2", None, None)
    first = (short / "answers.jsonl").read_text(encoding="utf-8").splitlines()[0]
    (short / "answers.jsonl").write_text(first + "\n", encoding="utf-8")  # interrupted: no error was written
    current = _saved_run(tmp_path, "3", None, None)
    assert previous_run(current, "hybrid") == good
