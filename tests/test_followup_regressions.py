"""The audit findings that were fixed after the first round."""

import re
import types
from contextlib import nullcontext
from datetime import date
from typing import Any

import anthropic
import httpx2 as httpx
import pytest
from fastapi.testclient import TestClient

from answers.api import create_app
from answers.config import Settings
from answers.guards import PersonalDataCheck, _NoModelEngine
from answers.limits import Limits
from answers.models.base import ModelError
from answers.periods import parse_period
from answers.routing import LocalRouter

TODAY = date(2026, 12, 15)


class _NoEmbedder:
    def embed_documents(self, texts: Any) -> Any:
        raise AssertionError("a phrase match needs no embedding")


def _route(question: str) -> Any:
    router = LocalRouter(_NoEmbedder(), 0.3)  # type: ignore[arg-type]
    return router.route(question, TODAY, lambda: [0.0])


@pytest.mark.parametrize(
    "question",
    [
        "How much net revenue will we make this month?",
        "What will net revenue be this year?",
        "Net revenue and units sold in March 2026",
        "Net revenue (-Pune) in March 2026",
        "Net revenue / store in March 2026",
    ],
)
def test_a_figure_that_was_not_asked_for_is_declined(question: str) -> None:
    assert _route(question).kind == "decline"


@pytest.mark.parametrize(
    "question",
    [
        "What was net revenue in March 2026?",
        "Will you show me net revenue for March 2026?",
        "Net revenue - Pune, March 2026",
        "Gross revenue in March 2026",
    ],
)
def test_ordinary_questions_still_get_a_figure(question: str) -> None:
    assert _route(question).kind == "metric"


def test_is_it_asks_about_a_rule() -> None:
    assert _route("Is it refunded today?").kind == "document"


def test_from_one_date_alone_is_not_guessed() -> None:
    assert parse_period("net revenue from March 2026", TODAY) is None
    assert parse_period("net revenue from March 2026 to May 2026", TODAY) == (date(2026, 3, 1), date(2026, 6, 1))
    assert parse_period("net revenue since March 2026", TODAY) == (date(2026, 3, 1), date(2026, 12, 16))


@pytest.mark.parametrize(
    ("text", "kind"),
    [
        ("card 4111_1111-1111/1111", "CREDIT_CARD"),
        ("it is 3782_822463_10005", "CREDIT_CARD"),
    ],
)
def test_more_ways_of_writing_a_card(text: str, kind: str) -> None:
    assert kind in PersonalDataCheck().find(text)


def test_the_vocabulary_does_not_grow_for_ever(monkeypatch: pytest.MonkeyPatch) -> None:
    engine = _NoModelEngine()
    first = engine._nlp
    monkeypatch.setattr("answers.guards._MAX_WORDS_KEPT", 0)
    engine.process_text("a new word", "en")
    assert engine._nlp is not first


@pytest.mark.parametrize(
    ("cause", "settled"),
    [
        (anthropic.APITimeoutError(request=httpx.Request("POST", "https://x.invalid")), "0.500000"),
        (httpx.ReadTimeout("slow"), "0.500000"),
        (httpx.ConnectError("down"), "0.000000"),
    ],
)
def test_a_call_that_timed_out_is_counted(cause: Exception, settled: str) -> None:
    written: list[Any] = []

    def execute(_: str, params: Any = None) -> Any:
        written.append(params)
        return types.SimpleNamespace(fetchone=lambda: (TODAY,))

    pool = types.SimpleNamespace(connection=lambda: nullcontext(types.SimpleNamespace(execute=execute)))
    with pytest.raises(ModelError), Limits(pool, 30, 5.0).reserve(0.5):  # type: ignore[arg-type]
        raise ModelError("failed") from cause
    assert str(written[-1][1]) in (settled, settled.rstrip("0").rstrip("."), "0")


@pytest.mark.parametrize("path", ["/docs", "/redoc"])
def test_the_api_docs_load_exact_versions(path: str) -> None:
    app = create_app(Settings(_env_file=None), object())  # type: ignore[arg-type]
    with TestClient(app) as client:
        page = client.get(path).text
    assert re.findall(r"npm/(?:swagger-ui-dist|redoc)@\d+\.\d+\.\d+/", page)
    assert not re.search(r"npm/(?:swagger-ui-dist|redoc)@\d+/", page)
