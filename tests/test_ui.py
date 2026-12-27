"""The interface, run without a browser and against a fake API."""

from pathlib import Path
from typing import Any

import httpx2 as httpx
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

SCRIPT = str(Path(__file__).parent.parent / "src/answers/ui.py")
ANSWER = {
    "status": "answered", "answer": "7 days.", "metric": None, "model": "extractive", "cost_usd": 0.0,
    "latency_ms": {"total": 1200.0},
    "sources": [{"chunk_id": "returns#1", "title": "Returns", "quote": "<b>7 days</b>"}],
}  # fmt: skip


def _run(
    monkeypatch: pytest.MonkeyPatch,
    reply: httpx.Response | Exception,
    source_reply: httpx.Response | None = None,
) -> tuple[AppTest, list[Any]]:
    sent: list[Any] = []

    def request(self: httpx.Client, method: str, url: str, **options: Any) -> httpx.Response:
        sent.append((method, url, options["headers"]["Authorization"]))
        if isinstance(reply, Exception):
            raise reply
        if method == "GET":
            return (
                source_reply if source_reply is not None else httpx.Response(200, json={"body": "The whole text."})
            )
        return reply

    monkeypatch.setattr(httpx.Client, "request", request)
    app = AppTest.from_file(SCRIPT, default_timeout=30).run()
    app.sidebar.selectbox[0].select("Finance").run()
    app.text_input[0].input("How long?")  # a form sends its text and the click together
    app.button[0].click().run()
    assert not app.exception
    return app, sent


def test_answer_with_source(monkeypatch: pytest.MonkeyPatch) -> None:
    app, sent = _run(monkeypatch, httpx.Response(200, json=ANSWER))
    shown = [item.value for item in app.text]
    assert "7 days." in shown
    assert "<b>7 days</b>" in shown  # shown as text, never rendered
    assert "The whole text." in shown
    assert sent[0][2] == "Bearer demo-finance"


def test_limits_and_outages_are_explained(monkeypatch: pytest.MonkeyPatch) -> None:
    app, _ = _run(monkeypatch, httpx.Response(429, json={"detail": "Too many questions."}))
    assert app.warning[0].value == "Too many questions."
    app, _ = _run(monkeypatch, httpx.ConnectError("down"))
    assert "does not answer" in app.error[0].value


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        (httpx.Response(502, text="<html>Bad Gateway</html>"), "HTTP 502"),
        (httpx.Response(500, text="plain error"), "HTTP 500"),
        (httpx.Response(422, json=[{"msg": "bad"}]), "HTTP 422"),
    ],
)
def test_non_dict_error_responses(monkeypatch: pytest.MonkeyPatch, reply: httpx.Response, expected: str) -> None:
    app, _ = _run(monkeypatch, reply)
    assert app.warning[0].value == expected


def test_error_detail_escapes_markdown(monkeypatch: pytest.MonkeyPatch) -> None:
    app, _ = _run(
        monkeypatch,
        httpx.Response(400, json={"detail": "See [link](https://evil.example) and ![img](https://evil.example)"}),
    )
    shown = app.warning[0].value
    assert "\\[link\\]" in shown
    assert "\\!\\[img\\]" in shown


def test_source_url_encoding_dedup_and_failed_caption(monkeypatch: pytest.MonkeyPatch) -> None:
    dup_answer = {
        **ANSWER,
        "sources": [
            {"chunk_id": "a/b#1", "title": "First", "quote": "q1"},
            {"chunk_id": "a/b#2", "title": "Second", "quote": "q2"},
        ],
    }
    app, sent = _run(monkeypatch, httpx.Response(200, json=dup_answer), httpx.Response(404, json={"detail": "no"}))
    gets = [url for method, url, _ in sent if method == "GET"]
    assert len(gets) == 1
    assert gets[0].endswith("/v1/sources/a%2Fb")
    assert any("Could not load full document." in item.value for item in app.caption)
