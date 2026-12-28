"""Rules that need no database and no model."""

import json
import logging
import re
import sys
import threading
import types
from collections.abc import Sequence
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any

import httpx2 as httpx
import pytest
from pydantic import SecretStr, ValidationError

from answers.config import DIMENSIONS, Settings, TokenEntry
from answers.domain import Chunk, Document, Hit
from answers.guards import IDENTITY_NUMBERS, InputRejected, PersonalDataCheck, clean_question
from answers.ingest import DocumentError, chunk_document, count_tokens, ingest, load_documents, parse_document
from answers.ingest.chunking import split_sections, split_sentences
from answers.ingest.pipeline import vector_literal
from answers.metrics import CATALOG, MetricRequest, MetricResult
from answers.metrics.catalog import CATEGORIES, CITIES, Unit, format_value
from answers.models.base import Embedded, ModelError
from answers.models.voyage import VoyageClient, VoyageEmbedder, VoyageReranker
from answers.retrieval.azure import (
    AzureSearcher,
    _validate_endpoint,
    access_filter,
    build_index,
    document_key,
    publish,
    upload_rows,
)
from answers.retrieval.rerank import rerank
from answers.retrieval.search import SearchError, chunk_sort_key
from answers.routing import ABOUT_A_RULE, LocalRouter
from corpus.generate import DOCUMENTS, generated_documents
from gold import reference as gold_reference
from tests.conftest import ROOT, WordReranker

TODAY = date(2026, 12, 15)
HEADER = "source_id: a-note\ntitle: A note\nowner: Ops\nallowed_roles: [staff]\nvalid_from: 2026-01-01\n"


# --- documents and chunks


def test_document_header() -> None:
    document = parse_document(f"---\n{HEADER}---\n\nText.", "a-note")
    assert (document.allowed_roles, document.valid_to, document.body) == (("staff",), None, "Text.")


@pytest.mark.parametrize(
    "text",
    [
        "no header",
        f"---\n{HEADER}---\n",  # empty
        f"---\n{HEADER.replace('[staff]', '[]')}---\nText",  # nobody could read it
        f"---\n{HEADER.replace('allowed_roles: [staff]', '')}---\nText",  # would be public by accident
        f"---\n{HEADER}valid_to: 2025-01-01\n---\nText",
        f"---\n{HEADER}secret: 1\n---\nText",  # a typing mistake in a field name
        f"---\n{HEADER.replace('a-note', 'other')}---\nText",
    ],
)
def test_a_document_with_a_bad_header_is_an_error(text: str) -> None:
    with pytest.raises(DocumentError):
        parse_document(text, "a-note")


def _document(body: str) -> Document:
    return Document("d", "Title", "Ops", ("staff",), TODAY, None, body)


def test_chunks_follow_headings_and_keep_every_sentence() -> None:
    sections = [f"## Part {i}\n" + " ".join(f"Sentence {i}-{j} is here." for j in range(12)) for i in range(5)]
    chunks = chunk_document(_document("\n\n".join(sections)), 60)
    assert len(chunks) > 5
    assert all(count_tokens(chunk.body) <= 60 for chunk in chunks)
    assert all(chunk.body.startswith("## Part") for chunk in chunks)
    joined = " ".join(chunk.body for chunk in chunks)
    assert all(f"Sentence {i}-{j} is here." in joined for i in range(5) for j in range(12))


def test_short_sections_share_a_chunk() -> None:
    chunks = chunk_document(_document("## A\nOne.\n\n## B\nTwo."), 100)
    assert [chunk.body for chunk in chunks] == ["## A\nOne.\n\n## B\nTwo."]
    assert chunks[0].text.startswith("Title\n")


def test_generated_documents_match_the_committed_files() -> None:
    for name, text in generated_documents().items():
        assert (DOCUMENTS / name).read_text(encoding="utf-8") == text, f"run `python -m corpus.generate`: {name}"


# --- guards


@pytest.fixture(scope="module")
def personal_data() -> PersonalDataCheck:
    return PersonalDataCheck()


@pytest.mark.parametrize(
    ("text", "kind"),
    [
        ("Write to ira.deshpande@personal.example", "EMAIL_ADDRESS"),
        ("Write to ops@warehouse.local", "EMAIL_ADDRESS"),
        ("Write to first.last+x@gmail.com.", "EMAIL_ADDRESS"),
        ("Call +91 98200 00101 now", "PHONE_NUMBER"),
        ("Card 4111 1111 1111 1111", "CREDIT_CARD"),
        ("His PAN is ABCPD1234F", "IN_PAN"),
    ],
)
def test_personal_data_is_found(personal_data: PersonalDataCheck, text: str, kind: str) -> None:
    assert kind in personal_data.find(text)


def test_no_false_alarm_in_any_document_for_all_staff(personal_data: PersonalDataCheck) -> None:
    for document in load_documents(Path(DOCUMENTS)):
        if "staff" in document.allowed_roles:
            assert personal_data.find(document.body) == set(), document.source_id


def test_public_contact_addresses_are_allowed(personal_data: PersonalDataCheck) -> None:
    assert personal_data.find("Write to support@marigold.example") == set()
    assert personal_data.find("INR 38,74,513.55 from 1 July 2026 to 30 September 2026") == set()


def test_question_is_cleaned_and_limited() -> None:
    assert clean_question("  what\x00 is\n\nthis\u200b ", 50) == "what is this"
    for bad in ("", " \n\t", "x" * 51):
        with pytest.raises(InputRejected):
            clean_question(bad, 50)


# --- metrics and routing


@pytest.mark.parametrize(
    ("value", "unit", "text"),
    [
        ("3874513.55", "inr", "INR 38,74,513.55"),
        ("-1234.5", "inr", "-INR 1,234.50"),
        ("999", "count", "999"),
        ("12345678", "count", "1,23,45,678"),
        ("8.333", "percent", "8.33%"),
    ],
)
def test_number_format(value: str, unit: Unit, text: str) -> None:
    assert format_value(Decimal(value), unit) == text


@pytest.mark.parametrize(
    ("value", "unit", "text"),
    [
        ("0.005", "inr", "INR 0.01"),
        ("-0.001", "inr", "INR 0.00"),
        ("-0.4", "count", "0"),
        ("-0.001", "percent", "0.00%"),
    ],
)
def test_number_format_round_half_up_and_negative_zero(value: str, unit: Unit, text: str) -> None:
    assert format_value(Decimal(value), unit) == text


@pytest.mark.parametrize("bad", [Decimal("NaN"), Decimal("Infinity"), Decimal("-Infinity")])
def test_number_format_rejects_non_finite(bad: Decimal) -> None:
    with pytest.raises(ValueError, match="finite"):
        format_value(bad, "inr")


def test_sentence_names_the_last_day_and_not_the_excluded_one() -> None:
    request = MetricRequest(metric="net_revenue", start=date(2026, 7, 1), end=date(2026, 10, 1), city="Pune")
    sentence = MetricResult(request, Decimal(1), "inr", "").sentence()
    assert sentence == "Net revenue in Pune from 1 July 2026 to 30 September 2026: INR 1.00."


@pytest.mark.parametrize(
    "change", [{"metric": "x"}, {"city": "Nagpur"}, {"category": "Cars"}, {"end": date(2026, 1, 1)}, {"sql": "x"}]
)
def test_a_metric_request_accepts_known_values_only(change: dict[str, Any]) -> None:
    valid = {"metric": "net_revenue", "start": date(2026, 7, 1), "end": date(2026, 10, 1)}
    MetricRequest(**valid)
    with pytest.raises(ValueError, match="1 validation error"):
        MetricRequest(**{**valid, **change})


def test_metric_sql_is_parameterised_and_reads_gold_only() -> None:
    assert len(CATALOG) == 9
    assert (CITIES, CATEGORIES) == (gold_reference.CITIES, gold_reference.CATEGORIES)
    assert "gold.fact_return" in CATALOG["refund_amount"].sql
    dml = re.compile(r"\b(insert|update|delete|drop|alter|create|truncate|grant|revoke)\b", re.I)
    relation = re.compile(r"\b(?:from|join)\s+([a-z_][a-z0-9_]*\.[a-z_][a-z0-9_]*)", re.I)
    for metric in CATALOG.values():
        assert "%(start)s" in metric.sql
        assert "%(end)s" in metric.sql
        assert not dml.search(metric.sql), metric.name
        stripped = metric.sql.strip().rstrip(";")
        assert ";" not in stripped, metric.name
        tables = relation.findall(metric.sql)
        assert tables, metric.name
        assert all(table.startswith("gold.") for table in tables), (metric.name, tables)


def test_migrations_static_contracts() -> None:
    chunks_sql = (ROOT / "src/answers/db/migrations/001_chunks.sql").read_text(encoding="utf-8")
    assert f"vector({DIMENSIONS})" in chunks_sql
    idx_sql = (ROOT / "src/answers/db/migrations/003_indexes_and_checks.sql").read_text(encoding="utf-8")
    for expected in (
        "request_window_start",
        "chunk_allowed_roles",
        "chunk_validity",
        "chunk_embedding_model",
        "answer_log_live_asked_at",
        "fillfactor = 50",
        "answer_log_route_check",
        "answer_log_status_check",
        "('document', 'metric', 'decline')",
        "('answered', 'not_found', 'unsupported', 'refused', 'truncated', 'blocked')",
    ):
        assert expected in idx_sql


class FlatEmbedder:
    """Every text gets the same vector, so only the similarity threshold decides."""

    model = family = "flat"

    def embed_documents(self, texts: Sequence[str]) -> Embedded:
        return Embedded([[1.0, 0.0] for _ in texts])

    def embed_query(self, text: str) -> Embedded:
        return Embedded([[0.0, 1.0]])


@pytest.fixture(scope="module")
def router() -> LocalRouter:
    return LocalRouter(FlatEmbedder(), 0.3)


def test_router_fills_in_the_filters(router: LocalRouter) -> None:
    route = router.route("Net revenue for toys in Bangalore last quarter?", TODAY, lambda: [0.0, 1.0])
    assert route.request == MetricRequest(
        metric="net_revenue", start=date(2026, 7, 1), end=date(2026, 10, 1), city="Bengaluru", category="Toys"
    )


@pytest.mark.parametrize(
    ("question", "kind"),
    [
        ("How is net revenue defined?", "document"),  # no period: a question about a rule
        ("What is the return window for electronics?", "document"),
        ("Who opened the office in November 2026?", "document"),  # a period, but no metric
        ("Net revenue in Pune and Mumbai last month?", "decline"),
        ("Net revenue in Nagpur last month?", "decline"),
    ],
)
def test_router_does_not_force_a_metric(router: LocalRouter, question: str, kind: str) -> None:
    assert router.route(question, TODAY, lambda: [0.0, 1.0]).kind == kind


# --- models and search backends


def test_rerank_is_stable_and_keeps_the_best() -> None:
    hits = [Hit(Chunk(str(i), str(i), "", body), 0.0) for i, body in enumerate(["b", "a b", "b", "a b c"])]
    result = rerank(WordReranker(), "a b c", hits, 3)
    assert [hit.chunk.chunk_id for hit in result.hits] == ["3", "1", "0"]
    assert rerank(WordReranker(), "a", [], 3).hits == []


def _voyage(*replies: httpx.Response) -> tuple[VoyageClient, list[dict[str, Any]]]:
    sent: list[dict[str, Any]] = []
    queue = list(replies)

    def handle(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return queue.pop(0)

    return VoyageClient("key", httpx.MockTransport(handle)), sent


def test_voyage_embeddings_are_put_back_in_order(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("time.sleep", lambda _: None)
    v0 = [1.0] * DIMENSIONS
    v1 = [2.0] * DIMENSIONS
    data = [{"index": 1, "embedding": v1}, {"index": 0, "embedding": v0}]
    client, sent = _voyage(
        httpx.Response(429), httpx.Response(200, json={"data": data, "usage": {"total_tokens": 7}})
    )
    result = VoyageEmbedder(client, "voyage-4-lite").embed_documents(["a", "b"])
    assert (result.vectors, result.tokens) == ([v0, v1], 7)
    assert len(sent) == 2  # the first one was turned away
    assert (sent[1]["input_type"], sent[1]["output_dimension"]) == ("document", DIMENSIONS)


def test_voyage_rerank_and_errors() -> None:
    data = [{"index": 1, "relevance_score": 0.9}, {"index": 0, "relevance_score": 0.1}]
    client, _ = _voyage(
        httpx.Response(200, json={"data": data, "usage": {"total_tokens": 5}}), httpx.Response(401)
    )
    reranker = VoyageReranker(client, "rerank-3-lite")
    assert reranker.score("q", ["a", "b"]).scores == [0.1, 0.9]
    with pytest.raises(ModelError, match="HTTP 401"):  # not repeated: it would fail again
        reranker.score("q", ["a"])


def test_azure_filter_has_the_same_rules_as_the_sql() -> None:
    assert access_filter({"staff", "hr"}, TODAY) == (
        "allowed_roles/any(r: search.in(r, 'hr,staff', ',')) and valid_from le 2026-12-15T00:00:00Z "
        "and (valid_to eq null or valid_to gt 2026-12-15T00:00:00Z)"
    )
    with pytest.raises(ValueError, match="not a role name"):
        access_filter({"x') or true or ('"}, TODAY)


def test_azure_search_request() -> None:
    pytest.importorskip("azure.search.documents")

    class Client:
        def search(self, **options: Any) -> list[dict[str, Any]]:
            self.options = options
            return [{"chunk_id": "a#1", "source_id": "a", "title": "A", "body": "B", "@search.score": 0.5}]

    client = Client()
    hits = AzureSearcher(client).search("q", [0.1], {"staff"}, TODAY, "hybrid", 5)
    assert hits == [Hit(Chunk("a#1", "a", "A", "B"), 0.5)]
    assert client.options["filter"] == access_filter({"staff"}, TODAY)
    assert client.options["vector_filter_mode"] == "preFilter"
    AzureSearcher(client).search("q", None, {"staff"}, TODAY, "words", 5)
    assert client.options["vector_queries"] is None


def test_azure_index_can_filter_on_every_access_field() -> None:
    pytest.importorskip("azure.search.documents")
    default_fields = {field.name: field for field in build_index("i").fields}
    assert len(default_fields) == 9
    assert "embedding_model" not in default_fields
    assert all(
        default_fields[name].filterable for name in ("allowed_roles", "valid_from", "valid_to", "source_id")
    )
    model_fields = {field.name: field for field in build_index("i", include_model=True).fields}
    assert model_fields["embedding_model"].filterable
    row8 = ("a#1", "a", "A", "B", ["staff"], TODAY, None, "[0.5,1]")
    row9 = (*row8, "voyage-4-lite")
    assert set(upload_rows([row8])[0]) == set(default_fields)
    assert set(upload_rows([row9])[0]) == set(model_fields)
    assert upload_rows([row8])[0]["embedding"] == [0.5, 1.0]
    assert document_key("a#1") == "a__1"
    assert document_key("a#1") != document_key("a__1")


def test_document_bom_crlf_block_scalar_blank_dedup_and_symlink(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = (
        "\ufeff---\r\n"
        "source_id: a-note\r\n"
        "title: |\r\n  A note\r\n  ---\r\n"
        "owner: ' Ops '\r\n"
        "allowed_roles: [hr, staff, hr]\r\n"
        "valid_from: 2026-01-01\r\n"
        "---\r\n\r\nBody text.\r"
    )
    doc = parse_document(raw, "a-note")
    assert doc.allowed_roles == ("hr", "staff")
    assert doc.owner == "Ops"
    assert "---" in doc.title
    assert doc.body == "Body text."
    with pytest.raises(DocumentError):
        parse_document(f"---\n{HEADER.replace('title: A note', 'title: "   "')}---\nText", "a-note")

    folder = tmp_path / "docs"
    folder.mkdir()
    outside = tmp_path / "outside.md"
    outside.write_text(f"---\n{HEADER}---\nBody", encoding="utf-8")
    link = folder / "a-note.md"
    link.write_text("placeholder", encoding="utf-8")
    real_resolve = Path.resolve

    def fake_resolve(self: Path, strict: bool = False) -> Path:
        if self == link:
            return outside
        return real_resolve(self, strict=strict)

    monkeypatch.setattr(Path, "resolve", fake_resolve)
    with pytest.raises(DocumentError, match="outside"):
        load_documents(folder)


def test_chunking_code_fences_abbreviations_paragraphs_oversized_and_split_sections() -> None:
    assert split_sections("  one \n\n\n two  \n\n ") == ["one", "two"]
    assert split_sentences("Dr. Rao met Mr. Sen. Rs. 100 e.g. tea vs. coffee Ltd. St. Done.") == [
        "Dr. Rao met Mr. Sen.",
        "Rs. 100 e.g. tea vs. coffee Ltd. St. Done.",
    ]
    body = "## Top\n```md\n# not heading\n```\n\nPara one.\n\nPara two."
    chunks = chunk_document(_document(body), 200)
    assert len(chunks) == 1
    assert "# not heading" in chunks[0].body

    long_para = "## Big\nAlpha beta gamma.\n\nDelta epsilon zeta."
    split_chunks = chunk_document(_document(long_para), 12)
    assert all(count_tokens(c.body) <= 12 for c in split_chunks)
    joined = "\n\n".join(c.body for c in split_chunks)
    assert "Alpha" in joined
    assert "zeta" in joined
    preserved = chunk_document(_document("## P\nOne.\n\nTwo.\n\n" + "Word " * 20), 20)
    assert "\n\n" in preserved[0].body
    oversized = chunk_document(_document("abcdefghij" + "1234567890" * 5), 5)
    assert oversized
    assert all(count_tokens(c.body) <= 5 for c in oversized)


def test_vector_literal_and_ingest_guards() -> None:
    assert vector_literal([1.0, 2.5]) == "[1,2.5]"
    for bad in ([True], [float("nan")], [float("inf")], [float("-inf")]):
        with pytest.raises(ValueError, match="non-finite"):
            vector_literal(bad)
    with pytest.raises(ValueError, match="empty"):
        ingest(object(), [], FlatEmbedder(), 100)  # type: ignore[arg-type]
    doc = _document("Hello")
    with pytest.raises(ValueError, match="share a source_id"):
        ingest(object(), [doc, doc], FlatEmbedder(), 100)  # type: ignore[arg-type]


def test_guards_obfuscation_surrogates_context_joiners_and_ids(personal_data: PersonalDataCheck) -> None:
    assert {"IN_AADHAAR", "IBAN_CODE"} <= IDENTITY_NUMBERS
    for obfuscated, kind in (
        ("\uff21\uff22\uff23\uff30\uff241234\uff26", "IN_PAN"),  # fullwidth NFKC
        ("A\u200bB\u200bC\u00adP\u00adD1234F", "IN_PAN"),  # ZWSP + soft hyphen
        ("ABC\nPD\n1234\nF", "IN_PAN"),  # newline-split PAN
        ("4111\n1111\n1111\n1111", "CREDIT_CARD"),
        ("ira.deshpande%40personal.example", "EMAIL_ADDRESS"),  # percent-encoded
        (r"ABCPD\u0031\u0032\u0033\u0034F", "IN_PAN"),  # JSON \uXXXX escape
        ("2341 2341 2346", "IN_AADHAAR"),  # valid Verhoeff Aadhaar
        ("GB82 WEST 1234 5698 7654 32", "IBAN_CODE"),
        ("order +91 98200 00101", "PHONE_NUMBER"),
        ("call 98200 00101", "PHONE_NUMBER"),
    ):
        assert kind in personal_data.find(obfuscated), obfuscated
    # Lone surrogates must not crash either find() or clean_question().
    assert personal_data.find("hello \ud800 world") == set()
    assert clean_question("hello \ud800 world", 50)
    # Non-phone 10-digit order IDs and YYYYMMDDHH timestamps are allowed.
    assert personal_data.find("Order ID 9876543210 created at 2026121510") == set()
    # Joiners preserved in Indic/emoji text, joiner-only rejected.
    assert clean_question("a\u200cb\u200dc\u200b", 50) == "a\u200cb\u200dc"
    with pytest.raises(InputRejected):
        clean_question("\u200c\u200d", 50)


def test_public_contact_exemption_checks_entity_type(monkeypatch: pytest.MonkeyPatch) -> None:
    check = PersonalDataCheck()

    class FakeResult:
        entity_type = "CUSTOM_ID"
        start = 0
        end = len("support@marigold.example")

    monkeypatch.setattr(check._analyzer, "analyze", lambda *_, **__: [FakeResult()])
    assert check.find("support@marigold.example") == {"CUSTOM_ID"}


def test_routing_rules_places_categories_and_concurrent_warm() -> None:
    assert ABOUT_A_RULE.search("What is the formula for net revenue?")
    assert ABOUT_A_RULE.search("Explain the return policy")
    assert ABOUT_A_RULE.search("What does net revenue mean?")
    assert ABOUT_A_RULE.search("How is net revenue calculated?")
    assert not ABOUT_A_RULE.search("mean order value last month")
    assert not ABOUT_A_RULE.search("gross margin calculated for Q2 FY27")

    class CountingEmbedder(FlatEmbedder):
        def __init__(self) -> None:
            self.calls = 0

        def embed_documents(self, texts: Sequence[str]) -> Embedded:
            self.calls += 1
            return Embedded([[1.0, 0.0] for _ in texts])

    embedder = CountingEmbedder()
    r = LocalRouter(embedder, 0.3)
    barrier = threading.Barrier(8)

    def worker() -> None:
        barrier.wait()
        r.warm()

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert embedder.calls == 1
    assert r.is_warm

    appliances = r.route("Net revenue for Home Appliances last quarter?", TODAY, lambda: [0.0, 1.0])
    assert appliances.request
    assert appliances.request.category == "Home Appliances"
    for bad_place in (
        "Net revenue in nagpur last month?",
        "Net revenue in Navi Mumbai last month?",
        "Net revenue in Nagpur and Pune last month?",
        "Net revenue in Pune and Nagpur last month?",
    ):
        assert r.route(bad_place, TODAY, lambda: [0.0, 1.0]).kind == "decline", bad_place
    # Q2 FY27 must not trigger false-positive unknown place "Q".
    fy = r.route("Return rate for Apparel in Q2 FY27?", TODAY, lambda: [0.0, 1.0])
    assert fy.kind == "metric"
    assert fy.request
    assert fy.request.category == "Apparel"


def test_rerank_guards_and_non_positive_keep() -> None:
    hits = [Hit(Chunk("a#1", "a", "A", "body"), 0.5)]
    assert rerank(WordReranker(), "q", hits, 0).hits == []
    assert rerank(WordReranker(), "q", hits, -1).hits == []

    class BadReranker:
        model = "bad"

        def __init__(self, scores: list[float]) -> None:
            self._scores = scores

        def score(self, question: str, texts: Sequence[str]) -> Any:
            from answers.models.base import Scored

            return Scored(self._scores, 1)

    for bad_scores in ([float("nan")], [float("inf")], [1.0, 2.0]):
        with pytest.raises(ModelError):
            rerank(BadReranker(bad_scores), "q", hits, 1)


def test_azure_security_sort_endpoint_publish_and_check(monkeypatch: pytest.MonkeyPatch) -> None:
    assert access_filter([], TODAY) == "false"
    for bad_role in ("st\u03b1ff", "role\u00b2", "UPPER"):
        with pytest.raises(ValueError, match="not a role name"):
            access_filter([bad_role], TODAY)
    assert document_key("a#1") != document_key("a__1")
    monkeypatch.setattr("answers.retrieval.azure.document_key", lambda _: "same")
    with pytest.raises(SearchError, match="collision"):
        upload_rows(
            [
                ("a#1", "a", "A", "B", ["staff"], TODAY, None, "[0.1]"),
                ("b#1", "b", "A", "B", ["staff"], TODAY, None, "[0.1]"),
            ]
        )
    monkeypatch.setattr("answers.retrieval.azure.document_key", document_key)
    with pytest.raises(ValueError, match="8 or 9"):
        upload_rows([("a#1", "a")])

    # Endpoint validation: https required off-loopback, http allowed on loopback.
    http_remote = Settings(_env_file=None).model_copy(
        update={"azure_search_endpoint": "http://example.search.windows.net"}
    )
    with pytest.raises(SearchError, match="https"):
        _validate_endpoint(http_remote)
    assert _validate_endpoint(http_remote.model_copy(update={"azure_search_endpoint": "http://127.0.0.1:8080"}))
    assert _validate_endpoint(
        http_remote.model_copy(update={"azure_search_endpoint": "https://example.search.windows.net"})
    )

    # Numeric sort for 12 chunks + OData injection check even with empty roles.
    class FakeClient:
        def __init__(self, rows: list[dict[str, Any]]) -> None:
            self.rows = rows
            self.closed = False

        def search(self, **_: Any) -> list[dict[str, Any]]:
            return self.rows

        def close(self) -> None:
            self.closed = True

    twelve = [
        {"chunk_id": f"a#{i}", "source_id": "a", "title": "A", "body": "B"}
        for i in [10, 2, 12, 1, 11, 3, 9, 4, 8, 5, 7, 6]
    ]
    with AzureSearcher(FakeClient(twelve), family="voyage-4") as searcher:
        assert [c.chunk_id for c in searcher.chunks_of(["a"], ["staff"], TODAY)] == [
            f"a#{i}" for i in range(1, 13)
        ]
        assert searcher.chunks_of(["a"], [], TODAY) == []
        assert searcher.chunks_of([], ["staff"], TODAY) == []
        with pytest.raises(ValueError, match="not a source id"):
            searcher.chunks_of(["a') or true or ('"], [], TODAY)
        assert searcher.search("q", None, [], TODAY, "words", 5) == []
        searcher.check()  # omitted embedding_model key is safe
    assert searcher._client.closed  # type: ignore[attr-defined]
    with pytest.raises(SearchError, match="empty"):
        AzureSearcher(FakeClient([])).check()
    with pytest.raises(SearchError, match="cannot be compared"):
        AzureSearcher(FakeClient([{"embedding_model": "other-model"}]), family="voyage-4").check()

    # Fake azure SDK modules to verify publish(): 1200-doc upload before 600-stale delete, batching <=500,
    # delete failure raises SearchError, empty delete skipped.
    events: list[tuple[str, int]] = []
    cred_calls = 0
    fail_delete = False
    stale_keys = [f"stale-{i}" for i in range(600)]

    class FakeRes:
        def __init__(self, key: str, succeeded: bool = True) -> None:
            self.key = key
            self.succeeded = succeeded

    class FakeIndexClient:
        def __init__(self, *_: Any) -> None:
            pass

        def __enter__(self) -> Any:
            return self

        def __exit__(self, *_: object) -> None:
            pass

        def create_or_update_index(self, *_: Any) -> None:
            events.append(("index", 1))

    class FakeWriteClient:
        def __init__(self, *_: Any) -> None:
            pass

        def __enter__(self) -> Any:
            return self

        def __exit__(self, *_: object) -> None:
            pass

        def merge_or_upload_documents(self, docs: list[dict[str, Any]]) -> list[FakeRes]:
            events.append(("upload", len(docs)))
            return [FakeRes(d["key"]) for d in docs]

        def search(self, **_: Any) -> list[dict[str, Any]]:
            return [{"key": k} for k in stale_keys]

        def delete_documents(self, docs: list[dict[str, Any]]) -> list[FakeRes]:
            events.append(("delete", len(docs)))
            return [FakeRes(d["key"], not (fail_delete and i == 0)) for i, d in enumerate(docs)]

    fake_az = types.ModuleType("azure.search.documents")
    fake_az.SearchClient = FakeWriteClient  # type: ignore[attr-defined]
    fake_idx = types.ModuleType("azure.search.documents.indexes")
    fake_idx.SearchIndexClient = FakeIndexClient  # type: ignore[attr-defined]
    fake_cred = types.ModuleType("azure.core.credentials")

    def make_cred(key: str) -> str:
        nonlocal cred_calls
        cred_calls += 1
        return key

    fake_cred.AzureKeyCredential = make_cred  # type: ignore[attr-defined]
    fake_idx_models = types.ModuleType("azure.search.documents.indexes.models")
    for cls_name in (
        "HnswAlgorithmConfiguration",
        "SearchableField",
        "SearchField",
        "SearchIndex",
        "SimpleField",
        "VectorSearch",
        "VectorSearchProfile",
    ):
        setattr(fake_idx_models, cls_name, lambda **kw: kw)
    fake_idx_models.SearchFieldDataType = types.SimpleNamespace(  # type: ignore[attr-defined]
        String="str", DateTimeOffset="dt", Single="f32", Collection=lambda x: f"[{x}]"
    )
    monkeypatch.setitem(sys.modules, "azure.search.documents", fake_az)
    monkeypatch.setitem(sys.modules, "azure.search.documents.indexes", fake_idx)
    monkeypatch.setitem(sys.modules, "azure.search.documents.indexes.models", fake_idx_models)
    monkeypatch.setitem(sys.modules, "azure.core.credentials", fake_cred)

    rows = [
        (f"doc-{i}#1", f"doc-{i}", "T", "B", ["staff"], TODAY, None, "[0.1,0.2]", "voyage-4-lite")
        for i in range(1200)
    ]

    class FakeConn:
        def execute(self, *_: Any) -> Any:
            return types.SimpleNamespace(fetchall=lambda: rows)

    az_settings = Settings(
        _env_file=None,
        azure_search_endpoint="https://example.search.windows.net",
        azure_search_api_key=SecretStr("az-key"),
    )
    assert publish(FakeConn(), az_settings) == 1200  # type: ignore[arg-type]
    assert cred_calls == 1
    upload_idx = [i for i, (kind, _) in enumerate(events) if kind == "upload"]
    delete_idx = [i for i, (kind, _) in enumerate(events) if kind == "delete"]
    assert max(upload_idx) < min(delete_idx)
    assert all(n <= 500 for kind, n in events if kind in ("upload", "delete"))
    assert [n for kind, n in events if kind == "upload"] == [500, 500, 200]
    assert [n for kind, n in events if kind == "delete"] == [500, 100]

    fail_delete = True
    with pytest.raises(SearchError, match="delete"):
        publish(FakeConn(), az_settings)  # type: ignore[arg-type]

    events.clear()
    fail_delete = False
    stale_keys = []
    publish(FakeConn(), az_settings)  # type: ignore[arg-type]
    assert all(kind != "delete" for kind, _ in events)

    events.clear()
    rows.clear()  # an index that was never ingested must not wipe the remote one
    with pytest.raises(SearchError, match="nothing to publish"):
        publish(FakeConn(), az_settings)  # type: ignore[arg-type]
    assert events == []


def test_chunk_sort_key_orders_numerically() -> None:
    chunks = [Chunk(f"x#{i}", "x", "T", "B") for i in (12, 2, 1)]
    assert [c.chunk_id for c in sorted(chunks, key=chunk_sort_key)] == ["x#1", "x#2", "x#12"]


def test_settings_token_entry_bounds_tz_masking_and_warnings(caplog: pytest.LogCaptureFixture) -> None:
    digest = "a" * 64
    entry = TokenEntry(user=" alice ", roles=("staff",))
    assert entry.user == "alice"
    for bad_token in (
        {"user": " ", "roles": ("staff",)},
        {"user": "a", "roles": ()},
        {"user": "a", "roles": ("BAD",)},
        {"user": "a", "roles": ("staff",), "extra": 1},
    ):
        with pytest.raises(ValidationError):
            TokenEntry.model_validate(bad_token)

    with pytest.raises(ValidationError):
        Settings(_env_file=None, api_tokens={"not-hex": entry})
    for bad_kwargs in (
        {"daily_spend_limit_usd": float("inf")},
        {"extractive_threshold": float("nan")},
        {"metric_similarity": 1.5},
        {"max_question_chars": 0},
        {"requests_per_minute": 10001},
        {"context_chunks": 20, "candidates": 5},
        {"business_tz": "No/SuchZone"},
        {"azure_search_endpoint": "http://example.search.windows.net"},
        {"answerer": "extractive", "rerank_enabled": False},
    ):
        with pytest.raises(ValidationError):
            Settings(_env_file=None, **bad_kwargs)

    with caplog.at_level(logging.WARNING):
        cfg = Settings(
            _env_file=None,
            api_tokens={digest: entry},
            database_url="postgresql://user:supersecret@localhost/db",
            admin_database_url="postgresql://admin:topsecret@localhost/db",
            business_tz="Asia/Kolkata",
        )
        Settings(_env_file=None, mcp_roles=[])
    assert "supersecret" not in repr(cfg)
    assert "topsecret" not in repr(cfg)
    assert "mcp_roles is empty" in caplog.text
    assert cfg.tz().key == "Asia/Kolkata"


def test_usage_statistics_are_off() -> None:
    import os

    assert os.environ["ORT_DISABLE_TELEMETRY"] == "1"
    assert os.environ["HF_HUB_DISABLE_TELEMETRY"] == "1"


def test_settings_defaults_point_at_the_app_role(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANSWERS_AS_OF", "2026-12-15")
    settings = Settings(_env_file=None)
    assert "answers_app" in settings.database_url
    assert settings.today() == TODAY
    assert "answers_app" not in repr(settings.app_password)


@pytest.mark.parametrize(
    "question",
    [
        "Net revenue excluding Pune last quarter?",
        "Net revenue outside Pune last quarter?",
        "Net revenue for all cities except Mumbai last month?",
        "Net revenue other than Electronics last month?",
        "Net revenue with Pune excluded last month?",
        "Net revenue before March 2026?",
    ],
)
def test_router_declines_what_the_metrics_cannot_express(router: LocalRouter, question: str) -> None:
    route = router.route(question, date(2026, 12, 15), lambda: [0.0])
    assert route.kind == "decline"
    assert route.request is None
    assert route.message


def test_a_document_that_is_not_utf8_is_an_error(tmp_path: Path) -> None:
    (tmp_path / "bad.md").write_bytes(b"\xff\xfe")
    with pytest.raises(DocumentError, match="UTF-8"):
        load_documents(tmp_path)
