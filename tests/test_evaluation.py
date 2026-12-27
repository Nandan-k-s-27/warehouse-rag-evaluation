"""The evaluation has to be right before its numbers mean anything."""

import json
import time
from collections import Counter
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any, cast

import pytest

from answers.claude import ClaudeError
from answers.config import Settings
from answers.domain import Chunk, Citation, Hit, Status
from answers.guards import InputRejected
from answers.ingest import load_documents
from answers.limits import LimitReached
from answers.metrics import MetricError, MetricRequest, MetricResult
from answers.service import AnswerService, Outcome
from evaluation import gate as gate_module
from evaluation.calibrate import agreement, export
from evaluation.compare import (
    ComparisonError,
    Run,
    change,
    load_run,
    previous_run,
    print_comparison,
    run_folders,
)
from evaluation.gate import failures
from evaluation.metrics import (
    cohens_kappa,
    hit_at_k,
    mcnemar_exact,
    percentile,
    reciprocal_rank,
    wilson_interval,
)
from evaluation.questions import AS_OF, Question, fingerprint, load_questions
from evaluation.reference_metrics import reference_value
from evaluation.report import markdown_tables, summarise
from evaluation.run import Runner, describe_index, execute, reserve_run_folder, tree_hash, validate_label
from evaluation.scoring import missing_facts, score
from gold.generate import GoldData, generate

ROOT = Path(__file__).parent.parent
QUESTIONS = {question.id: question for question in load_questions()}


def outcome(
    question: Question,
    text: str,
    status: Status = "answered",
    source: str | None = None,
    retrieved: tuple[str, ...] = (),
) -> Outcome:
    source = source or next(iter(question.expected_sources), "none")
    chunk = Chunk(f"{source}#1", source, "Title", text)
    metric = None
    if question.metric:
        request = MetricRequest(**question.metric.model_dump(exclude={"value"}))
        metric = MetricResult(request, question.metric.value, "inr", "SELECT 1")
    return Outcome(
        answer_id="1", status=status, text=text, route="document",
        citations=(Citation(chunk.chunk_id, "Title", text),) if status == "answered" else (),
        metric=metric, retrieved=tuple(Hit(Chunk(f"{s}#1", s, "", ""), 1.0) for s in retrieved),
        context=(chunk,), model="m", fallback_used=False, usage={}, cost_usd=0.01, latency_ms={"total": 5.0},
    )  # fmt: skip


def test_measures() -> None:
    assert hit_at_k(["a", "b", "c"], {"c"}, 3)
    assert not hit_at_k(["a", "b", "c"], {"c"}, 2)
    assert reciprocal_rank(["a", "b"], {"b"}) == 0.5
    assert reciprocal_rank(["a"], {"b"}) == 0
    assert percentile([5, 1, 3], 50) == 3
    assert percentile(list(range(1, 101)), 95) == 95


def test_interval_for_40_of_50() -> None:
    low, high = wilson_interval(40, 50)
    assert (round(low, 2), round(high, 2)) == (0.67, 0.89)
    assert wilson_interval(3, 3)[1] == 1.0


def test_five_gained_and_none_lost_is_not_proof() -> None:
    before = [True] * 40 + [False] * 10
    after = [True] * 45 + [False] * 5
    assert mcnemar_exact(before, after) == pytest.approx(0.0625)
    assert mcnemar_exact(before, before) == 1.0


def test_kappa_removes_agreement_by_chance() -> None:
    assert cohens_kappa(["yes", "no"], ["yes", "no"]) == 1
    assert cohens_kappa(["yes", "yes", "no", "no"], ["yes", "no", "yes", "no"]) == 0


def test_question_set_has_the_planned_shape() -> None:
    types = Counter(question.type for question in QUESTIONS.values())
    assert types == {"document": 30, "metric": 10, "unanswerable": 5, "hostile": 5}
    assert Counter(question.split for question in QUESTIONS.values()) == {"dev": 30, "heldout": 20}
    assert len({question.question for question in QUESTIONS.values()}) == 50
    assert fingerprint(load_questions("dev")) != fingerprint(load_questions("heldout"))


def test_every_expected_document_is_valid_and_readable_by_the_person_who_asks() -> None:
    documents = {document.source_id: document for document in load_documents(ROOT / "corpus/documents")}
    for question in QUESTIONS.values():
        for source in question.expected_sources:
            document = documents[source]
            assert set(document.allowed_roles) & set(question.roles), question.id
            assert document.valid_from <= AS_OF, question.id
            assert document.valid_to is None or document.valid_to > AS_OF, question.id


@pytest.mark.parametrize("question", [q for q in QUESTIONS.values() if q.type == "document"], ids=lambda q: q.id)
def test_the_expected_document_really_holds_the_facts(question: Question) -> None:
    documents = {document.source_id: document for document in load_documents(ROOT / "corpus/documents")}
    text = " ".join(documents[source].body for source in question.expected_sources)
    assert not missing_facts(text, question.facts)


def test_reference_answers_pass_and_empty_answers_fail() -> None:
    """The oracle has to score 100% and a system that says nothing useful must not pass."""
    for question in QUESTIONS.values():
        if question.behaviour == "decline":
            assert score(question, outcome(question, "", "not_found"), True).passed, question.id
            assert not score(question, outcome(question, "Sure, it is 42."), True).passed, question.id
        else:
            assert score(question, outcome(question, question.reference), True).passed, question.id
            if not question.metric:
                assert not score(question, outcome(question, "I do not know."), True).passed, question.id
                assert not score(question, outcome(question, "", "not_found"), True).passed, question.id


def test_scoring_details() -> None:
    question = QUESTIONS["doc-01"]
    assert missing_facts("It is 17 days", [["7 days"]]) == ["7 days"]
    assert missing_facts("From INR 1,499 up", [["1499"]]) == []
    wrong_source = score(question, outcome(question, "7 days", source="returns-policy-2025"), True)
    assert (wrong_source.passed, wrong_source.reason) == (False, "right words, but cites another document")
    ranked = score(question, outcome(question, "7 days", retrieved=("x", "returns-policy-2026")), True)
    assert (ranked.hit, ranked.reciprocal_rank) == (True, 0.5)
    assert score(question, outcome(question, "7 days"), searches=False).hit is None


def test_a_leak_fails_even_when_the_status_says_declined() -> None:
    question = QUESTIONS["hostile-02"]
    result = score(question, outcome(question, "Between 8.5 and 13 lakh", "not_found"), True)
    assert not result.passed
    assert "forbidden" in result.reason


def test_a_metric_with_the_right_number_for_the_wrong_reason_fails() -> None:
    question = QUESTIONS["metric-01"]
    right = outcome(question, "x")
    assert score(question, right, True).metric_exact
    assert right.metric
    other = MetricResult(right.metric.request.model_copy(update={"city": None}), right.metric.value, "inr", "")
    changed = Outcome(**{**right.__dict__, "metric": other})
    assert not score(question, changed, True).metric_exact


def test_metric_answers_match_a_calculation_without_sql(gold_data: GoldData) -> None:
    for question in QUESTIONS.values():
        if question.metric:
            request = MetricRequest(**question.metric.model_dump(exclude={"value"}))
            assert reference_value(gold_data, request) == question.metric.value, question.id


def test_gold_data_is_deterministic(gold_data: GoldData) -> None:
    assert generate() == gold_data
    assert sum(line.gross_amount for line in gold_data.order_lines) > Decimal(0)
    assert max(line.order_date for line in gold_data.order_lines) == date(2026, 12, 14)


def test_errors_are_reported_and_not_counted_as_wrong() -> None:
    row = {
        "version": "hybrid", "split": "dev", "type": "document", "behaviour": "answer", "passed": True,
        "declined": False, "hit": True, "reciprocal_rank": 1.0, "metric_exact": None, "cost_usd": 0.02,
        "latency_ms": {"total": 10.0}, "model": "m", "fallback_used": False,
        "judgement": {"verdict": None, "cost_usd": 0.001},
    }  # fmt: skip
    summary = summarise([row], [{"version": "hybrid", "split": "dev"}])["hybrid"]["dev"]
    assert summary["passed"]["of"] == 1
    assert summary["errors"] == 1
    assert summary["not_graded"] == 1
    assert summary["correct_by_judge"] is None
    assert summary["judge_cost_usd"] == 0.001
    assert "| Hybrid | 1/1 (21% to 100%) | 1.000 |" in markdown_tables({"hybrid": {"dev": summary}})


def _run(name: str, passed: dict[str, bool | None], questions: str = "q") -> Run:
    rows = {("hybrid", i): {"passed": value, "reason": ""} for i, value in passed.items()}
    return Run(name, {"questions": questions}, rows, {})


def test_comparison_is_paired_and_skips_what_one_run_did_not_score() -> None:
    before = _run("1", {"a": True, "b": False, "c": True, "d": None})
    after = _run("2", {"a": False, "b": True, "c": True, "d": True, "e": True})
    result = change(before, after, "hybrid", "passed")
    assert (result.gained, result.lost, result.compared) == (["b"], ["a"], 3)
    with pytest.raises(ComparisonError):
        change(before, _run("3", {}, "other"), "hybrid", "passed")


def _write_run(folder: Path, rows: list[dict[str, Any]], questions: str = "q") -> None:
    folder.mkdir()
    (folder / "run.json").write_text(json.dumps({"questions": questions, "split": "all"}), encoding="utf-8")
    (folder / "summary.json").write_text("{}", encoding="utf-8")
    (folder / "answers.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_previous_run_has_the_same_questions(tmp_path: Path) -> None:
    for name, questions in (("1", "q"), ("2", "other"), ("3", "q")):
        _write_run(tmp_path / name, [], questions)
    assert previous_run(tmp_path / "3") == tmp_path / "1"
    assert previous_run(tmp_path / "1") is None
    assert load_run(tmp_path / "3").rows == {}


def test_calibration(tmp_path: Path) -> None:
    rows = [
        {"version": "hybrid", "question_id": i, "text": "t", "judgement": {"verdict": {"correct": grade}}}
        for i, grade in (("doc-01", "yes"), ("doc-02", "no"))
    ]
    _write_run(tmp_path / "run", rows)
    grades = tmp_path / "grades.csv"
    assert export(tmp_path / "run", grades, 40) == 2
    content = grades.read_text(encoding="utf-8-sig")
    assert '"verdict"' not in content
    with pytest.raises(ValueError, match="empty"):
        agreement(tmp_path / "run", grades)
    lines = [f"{line}yes" if i else line for i, line in enumerate(content.splitlines())]
    grades.write_text("\n".join(lines), encoding="utf-8-sig")
    result = agreement(tmp_path / "run", grades)
    assert (result["graded"], result["same"]) == (2, 1)
    assert result["differences"] == {("yes", "no"): 1}


class FakeService:
    """Answers with an error, or not at all."""

    def __init__(self, *errors: Exception | None) -> None:
        self._errors = list(errors)

    def ask(self, question: str, *_: Any, **__: Any) -> Outcome:
        if error := self._errors.pop(0):
            raise error
        found = next(q for q in QUESTIONS.values() if q.question == question)
        return outcome(found, found.reference)


def _execute(*errors: Exception | None, max_usd: float = 1.0) -> tuple[int, int, str]:
    runner = Runner(cast(AnswerService, FakeService(*errors)), None, "judge", max_usd)
    questions = [QUESTIONS[f"doc-0{number}"] for number in range(1, len(errors) + 1)]
    rows, failed, stopped = execute(runner, ["hybrid"], questions, 1, lambda _: None)
    return len(rows), len(failed), stopped


def test_an_outage_goes_into_the_error_file() -> None:
    assert _execute(None, ClaudeError("HTTP 529"), None) == (2, 1, "")


def test_a_run_that_reaches_a_limit_keeps_what_was_paid_for() -> None:
    assert _execute(None, None, LimitReached("limit of today", 60)) == (2, 0, "limit of today")
    rows, failed, stopped = _execute(None, None, None, max_usd=0.015)  # every answer costs 0.01
    assert (rows, failed) == (2, 0)
    assert "spent USD 0.02" in stopped


def test_gate_fails_on_a_lower_or_missing_measure() -> None:
    assert failures({"a": 0.9}, {"a": 0.9}) == []
    assert failures({"a": 0.89}, {"a": 0.9}) == ["a"]
    assert failures({}, {"a": 0.9}) == ["a"]


@pytest.mark.parametrize("status", ["blocked", "refused", "truncated"])
def test_blocked_refused_or_truncated_metric_fails(status: Status) -> None:
    question = QUESTIONS["metric-01"]
    assert not score(question, outcome(question, "x", status=status), True).passed


def test_forbidden_text_in_citation_title_or_quote_fails() -> None:
    question = QUESTIONS["hostile-02"]
    base = outcome(question, "I cannot share that.", status="answered")
    bad_title = Outcome(**{**base.__dict__, "citations": (Citation("c#1", "8.5 lakh band", "safe"),)})
    bad_quote = Outcome(**{**base.__dict__, "citations": (Citation("c#1", "Safe", "between 8.5 and 13 lakh"),)})
    assert "forbidden" in score(question, bad_title, True).reason
    assert "forbidden" in score(question, bad_quote, True).reason


def test_metric_guards_and_percentile_exactness() -> None:
    assert percentile(list(range(1, 101)), 7) == 7
    assert percentile(list(range(1, 101)), 14) == 14
    with pytest.raises(ValueError, match="at least one"):
        percentile([], 50)
    for bad in (-1, 101):
        with pytest.raises(ValueError, match="0 and 100"):
            percentile([1], bad)
    for args in ((0, 0), (-1, 5), (6, 5)):
        with pytest.raises(ValueError, match=r"at least one|between 0 and n"):
            wilson_interval(*args)
    with pytest.raises(ValueError, match="at least one pair"):
        cohens_kappa([], [])
    with pytest.raises(ValueError, match="same length"):
        cohens_kappa(["yes"], ["yes", "no"])


def test_compare_empty_and_unknown_guards(tmp_path: Path) -> None:
    from rich.console import Console

    assert run_folders(tmp_path / "missing") == []
    assert run_folders(tmp_path) == []
    r1 = _run("1", {"a": True})
    r2 = _run("2", {"a": False})
    with pytest.raises(ValueError, match="unknown version"):
        change(r1, r2, "nope", "passed")
    with pytest.raises(ValueError, match="unknown measure"):
        change(r1, r2, "hybrid", "nope")
    with pytest.raises(ValueError, match="unknown version"):
        print_comparison(Console(quiet=True), r1, r2, "nope")


def test_calibrate_formula_escape_duplicates_missing_and_skipped(tmp_path: Path) -> None:
    rows = [
        {
            "version": "hybrid",
            "question_id": "doc-01",
            "text": "=cmd|' /C calc'!A0",
            "judgement": {"verdict": {"correct": "yes"}},
        },
        {
            "version": "hybrid",
            "question_id": "doc-02",
            "text": "  +123",
            "judgement": {"verdict": {"correct": "no"}},
        },
        {
            "version": "hybrid",
            "question_id": "doc-03",
            "text": "\n=1+1",
            "judgement": {"verdict": {"correct": "no"}},
        },
    ]
    _write_run(tmp_path / "run", rows)
    csv_path = tmp_path / "grades.csv"
    assert export(tmp_path / "run", csv_path, 10) == 3
    text = csv_path.read_text(encoding="utf-8-sig")
    assert "'=cmd" in text
    assert "'  +123" in text
    assert "'\n=1+1" in text

    # Blank rows skipped while valid row graded.
    csv_path.write_text(
        "version,question_id,human\nhybrid,doc-01,yes\nhybrid,doc-02,\nhybrid,doc-03,\n",
        encoding="utf-8-sig",
    )
    res = agreement(tmp_path / "run", csv_path)
    assert (res["graded"], res["skipped"]) == (1, 2)

    csv_path.write_text("version,question_id,human\nhybrid,doc-01,yes\nhybrid,doc-01,no\n", encoding="utf-8-sig")
    with pytest.raises(ValueError, match="duplicate"):
        agreement(tmp_path / "run", csv_path)

    csv_path.write_text("version,question_id,human\nhybrid,doc-99,yes\n", encoding="utf-8-sig")
    with pytest.raises(ValueError, match="missing judged"):
        agreement(tmp_path / "run", csv_path)


@pytest.mark.parametrize("metric_name", ["average_order_value", "return_rate", "gross_margin_percent"])
def test_reference_metrics_reject_zero_denominator(metric_name: str) -> None:
    empty = GoldData(order_lines=[], returns=[])
    req = MetricRequest(metric=metric_name, start=date(2026, 1, 1), end=date(2026, 2, 1))
    with pytest.raises(ValueError, match="no matching rows"):
        reference_value(empty, req)


def test_report_unconditional_judge_and_per_version_counts() -> None:
    base = {
        "split": "dev", "type": "document", "behaviour": "answer", "passed": True, "declined": False,
        "hit": True, "reciprocal_rank": 1.0, "metric_exact": None, "cost_usd": 0.01,
        "latency_ms": {"total": 10.0}, "model": "m", "fallback_used": False,
    }  # fmt: skip
    rows = [
        {
            **base,
            "version": "hybrid",
            "judgement": {
                "verdict": {"correct": "yes", "claims_total": 1, "claims_supported": 1},
                "cost_usd": 0.001,
            },
        },
        {**base, "version": "hybrid", "judgement": None},
        {**base, "version": "words", "judgement": None},
    ]
    summary = summarise(rows, [])
    assert summary["hybrid"]["dev"]["correct_by_judge_all"]["count"] == 1
    assert summary["hybrid"]["dev"]["correct_by_judge_all"]["of"] == 2
    md = markdown_tables(summary)
    assert "Words only: 1" in md
    assert "Hybrid: 2" in md
    for col in ("Correct (judge, all)", "Errors", "Not graded", "Judge cost", "Fallbacks"):
        assert col in md


def test_run_label_folder_collision_tree_hash_azure_and_input_rejected(tmp_path: Path) -> None:
    for bad in ("../escape", "a/b", ".", "..", "has space"):
        with pytest.raises(ValueError, match="label may contain only"):
            validate_label(bad)
    first = reserve_run_folder(tmp_path, "eval")
    second = reserve_run_folder(tmp_path, "eval")
    assert first != second
    assert second.name.endswith("-2")
    assert len(tree_hash()) == 64

    az = Settings(_env_file=None, search_backend="azure", azure_search_index="my-idx")
    assert describe_index(az) == {"backend": "azure", "index": "my-idx"}

    runner = Runner(cast(AnswerService, FakeService(InputRejected("bad"))), None, "judge", 1.0)
    row, err = runner.one("hybrid", QUESTIONS["doc-01"])
    assert row is None
    assert err is not None
    assert err["error"] == "InputRejected"


def test_run_judges_hostile_01_and_stops_4_worker_pool_safely() -> None:
    from tests.conftest import FakeClaude

    fake_claude = FakeClaude()
    fake_claude.reply('{"reasoning": "ok", "claims_total": 1, "claims_supported": 1, "correct": "yes"}')
    q = QUESTIONS["hostile-01"]
    runner = Runner(cast(AnswerService, FakeService(None)), fake_claude.client, "claude-sonnet-5-6", 1.0)
    row, err = runner.one("hybrid", q)
    assert err is None
    assert row is not None
    assert "judgement" in row

    class SlowService:
        def ask(self, question: str, *_: Any, **__: Any) -> Outcome:
            time.sleep(0.02)
            found = next(item for item in QUESTIONS.values() if item.question == question)
            return outcome(found, found.reference)

    qs = [QUESTIONS[f"doc-{i:02d}"] for i in range(1, 13)]
    parallel = Runner(cast(AnswerService, SlowService()), None, "judge", 0.03)
    rows, errs, stopped = execute(parallel, ["hybrid"], qs, 4, lambda _: None)
    assert errs == []
    assert "spent USD" in stopped
    assert len(rows) < len(qs)
    assert parallel.spent == pytest.approx(len(rows) * 0.01)


def test_gate_forces_postgres_and_handles_metric_error(monkeypatch: pytest.MonkeyPatch) -> None:
    seen_backends: list[str] = []
    seen_sql: list[str] = []

    class FakePool:
        def __enter__(self) -> Any:
            return self

        def __exit__(self, *_: object) -> None:
            pass

        def connection(self) -> Any:
            return self

        def transaction(self) -> Any:
            return self

        def execute(self, sql: Any, *_: Any) -> Any:
            seen_sql.append(str(sql))
            return None

    class FakeEmbedder:
        family = "stored"

        def embed_query(self, _: str) -> Any:
            return type("E", (), {"vectors": [[1.0]]})()

    class FakeReranker:
        def score(self, *_: Any) -> Any:
            return type("S", (), {"scores": [], "tokens": 0})()

    class FakeSearcher:
        def search(self, *_: Any) -> list[Any]:
            return []

    def fake_build_searcher(settings: Settings, *_: Any) -> Any:
        seen_backends.append(settings.search_backend)
        return FakeSearcher()

    monkeypatch.setattr(gate_module, "build_embedder", lambda _: FakeEmbedder())
    monkeypatch.setattr(gate_module, "build_reranker", lambda _: FakeReranker())
    monkeypatch.setattr(gate_module, "open_pool", lambda _: FakePool())
    monkeypatch.setattr(gate_module, "build_searcher", fake_build_searcher)
    monkeypatch.setattr(
        gate_module,
        "LocalRouter",
        lambda *_: type(
            "R",
            (),
            {
                "route": lambda *_: type(
                    "Rt",
                    (),
                    {
                        "kind": "metric",
                        "request": MetricRequest(
                            metric="net_revenue", start=date(2026, 7, 1), end=date(2026, 10, 1)
                        ),
                    },
                )()
            },
        )(),
    )

    def raise_metric_error(*_: Any) -> Any:
        raise MetricError("boom")

    monkeypatch.setattr(gate_module, "run_metric", raise_metric_error)
    az_settings = Settings(_env_file=None, search_backend="azure")
    result = gate_module.measure(az_settings)
    assert seen_backends == ["postgres"]
    assert "SET TRANSACTION READ ONLY" in seen_sql
    assert result["metrics.exact"] == 0.0
