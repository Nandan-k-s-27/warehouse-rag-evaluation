"""The local router must not answer a different question from the one that was asked."""

from collections.abc import Sequence
from datetime import date

import pytest

from answers.metrics import CATALOG, MetricRequest
from answers.models.base import Embedded
from answers.routing import LocalRouter, Route

TODAY = date(2026, 12, 15)


class OneHotEmbedder:
    """One direction for each metric, so that a test chooses which metric is closest in meaning."""

    model = family = "one-hot"

    def embed_documents(self, texts: Sequence[str]) -> Embedded:
        return Embedded([[float(i == j) for j in range(len(texts))] for i in range(len(texts))])

    def embed_query(self, text: str) -> Embedded:
        raise NotImplementedError


def route(question: str, closest: str = "net_revenue") -> Route:
    vector = [float(name == closest) for name in CATALOG]
    return LocalRouter(OneHotEmbedder(), 0.3).route(question, TODAY, lambda: vector)


@pytest.mark.parametrize(
    "question",
    [
        # Places, stores and channels that are not a filter
        "Nagpur net revenue last month",
        "Online net revenue last month",
        "Net revenue in the West region last month",
        "Net revenue for Kothrud last month",
        "Net revenue at the Andheri store last month",
        "Net revenue for Pune vs Nagpur last month",
        "Net revenue in New Pune last month",
        "in-store net revenue last month",
        # Leaving one city out
        "Net revenue not Pune last month",
        "Net revenue for all cities but Pune last month",
        "Net revenue excluding the city of Pune last month",
        "Net revenue with no Pune last month",
        "Net revenue leaving out Pune last month",
        "Net revenue for non-Pune stores last month",
        # Another measure or a breakdown
        "How many units were returned last month?",
        "Net revenue by city last month",
        "Highest net revenue last month",
        "Net revenue forecast last month",
        "How many orders did we cancel last month?",
        "Number of orders cancelled last month",
        "Net revenue excluding returns last month",
        "Average net revenue per store last month",
        "Net revenue and gross margin last month",
    ],
)
def test_a_word_that_cannot_be_applied_is_declined(question: str) -> None:
    result = route(question)
    assert (result.kind, result.request) == ("decline", None)
    assert "no store" not in result.message


@pytest.mark.parametrize(
    "question",
    [
        "Net revenue for laptops last month",
        "Net revenue last month compared",
        "Net revenue for shops in Andheri last month",
    ],
)
def test_no_false_claim_about_stores(question: str) -> None:
    result = route(question)
    assert result.kind == "decline"
    assert "no store" not in result.message


def test_the_message_names_the_unused_words() -> None:
    assert "'nagpur'" in route("Nagpur net revenue last month").message


@pytest.mark.parametrize(
    "question",
    [
        "Units returned last month",
        "Discounts given last month",
        "Online sales last month",
        "Gross profit last month",
        "How many stores do we have in FY26",
        "What is the number of stores in FY26",
    ],
)
@pytest.mark.parametrize("closest", CATALOG)
def test_closeness_in_meaning_alone_does_not_give_a_figure(question: str, closest: str) -> None:
    assert route(question, closest).kind == "document"


@pytest.mark.parametrize(
    ("question", "closest", "start", "end", "city"),
    [
        ("Refunds last month", "refund_amount", "2026-11-01", "2026-12-01", None),
        ("How many shoppers bought something last month?", "active_customers", "2026-11-01", "2026-12-01", None),
        ("What percentage was returned in FY26?", "return_rate", "2025-04-01", "2026-04-01", None),
        ("How much money did we make in Pune last month?", "net_revenue", "2026-11-01", "2026-12-01", "Pune"),
    ],
)
def test_meaning_alone_is_enough_when_every_word_fits(
    question: str, closest: str, start: str, end: str, city: str | None
) -> None:
    assert route(question, closest).request == MetricRequest(
        metric=closest, start=date.fromisoformat(start), end=date.fromisoformat(end), city=city
    )


@pytest.mark.parametrize(
    ("question", "metric", "start", "end", "city", "category"),
    [
        ("What was net revenue last month?", "net_revenue", "2026-11-01", "2026-12-01", None, None),
        ("Please can you tell me the net revenue for Pune last month?", "net_revenue", "2026-11-01", "2026-12-01",
         "Pune", None),
        ("What is the total net revenue across all stores this year?", "net_revenue", "2026-01-01", "2026-12-16",
         None, None),
        ("How much revenue did the Mumbai stores make last quarter?", "net_revenue", "2026-07-01", "2026-10-01",
         "Mumbai", None),
        ("May I see net revenue for March 2026?", "net_revenue", "2026-03-01", "2026-04-01", None, None),
        ("net sales figure for last month", "net_revenue", "2026-11-01", "2026-12-01", None, None),
        ("Pune net revenue, last month - quick!", "net_revenue", "2026-11-01", "2026-12-01", "Pune", None),
        ("How many orders did Pune get in October 2026?", "order_count", "2026-10-01", "2026-11-01", "Pune", None),
        ("How many units of toys did we sell in November 2026?", "units_sold", "2026-11-01", "2026-12-01", None,
         "Toys"),
        ("What's our AOV for FY26?", "average_order_value", "2025-04-01", "2026-04-01", None, None),
        ("What was our margin on furniture last month?", "gross_margin_percent", "2026-11-01", "2026-12-01", None,
         "Furniture"),
        ("Net revenue for Pune's stores last month", "net_revenue", "2026-11-01", "2026-12-01", "Pune", None),
        ("What were gross sales for grocery in Chennai during Q2 FY27?", "gross_sales", "2026-07-01",
         "2026-10-01", "Chennai", "Grocery"),
        ("How much did we make in net revenue last month?", "net_revenue", "2026-11-01", "2026-12-01", None, None),
        ("Net revenue for the month of March 2026", "net_revenue", "2026-03-01", "2026-04-01", None, None),
        ("gross sales before discounts in March 2026", "gross_sales", "2026-03-01", "2026-04-01", None, None),
        ("Net revenue in New Delhi between 1 and 15 April 2026", "net_revenue", "2026-04-01", "2026-04-16",
         "Delhi", None),
    ],
)  # fmt: skip
def test_chatty_questions_are_still_answered(
    question: str, metric: str, start: str, end: str, city: str | None, category: str | None
) -> None:
    assert route(question).request == MetricRequest(
        metric=metric, start=date.fromisoformat(start), end=date.fromisoformat(end), city=city, category=category
    )


def test_two_cities_are_still_declined_as_such() -> None:
    assert route("Net revenue in Pune and Mumbai last month?").message == (
        "Please ask about one city and one category at a time."
    )


@pytest.mark.parametrize(
    "question",
    [
        "Within how many days is a UPI payment refunded?",
        "Can an opened laptop be refunded after 10 days?",
        "Are refunds paid in cash on the same day?",
        "Are customers refunded on the same day?",
        "What is our staff turnover in the first year?",
        "May I get refunded after 30 days?",
        "How many days until a card payment is refunded?",
        "Is revenue recognised each month?",
    ],
)
def test_a_document_question_with_a_date_word_stays_a_document_question(question: str) -> None:
    assert route(question, "refund_amount").kind == "document"


@pytest.mark.parametrize(
    "words",
    [
        "last 7 days",
        "for the last two weeks",
        "this week",
        "for the past month",
        "for the financial year 2026",
        "in '25",
        "year-to-date",
        "for last March",
        "for Pune in the previous 3 months",
    ],
)
def test_a_metric_question_with_an_unclear_period_is_still_declined(words: str) -> None:
    assert route(f"net revenue {words}").kind == "decline"


@pytest.mark.parametrize(
    ("question", "closest"),
    [
        ("How many stores made revenue last month?", "net_revenue"),
        ("How many cities made revenue last month?", "net_revenue"),
        ("How many shops sold toys last month?", "units_sold"),
        ("How many Pune stores made revenue last month?", "net_revenue"),
        ("How many stores in Pune made revenue last month?", "net_revenue"),
        ("Which stores made revenue last month?", "net_revenue"),
        ("Show me the stores with refunds paid last month", "refund_amount"),
        ("How many refunds last month?", "refund_amount"),
        ("Net revenue in $ last month", "net_revenue"),
        ("Net revenue in \u20ac last month", "net_revenue"),
        ("Net revenue in \u00a3 last month", "net_revenue"),
    ],
)
def test_a_different_measure_is_declined(question: str, closest: str) -> None:
    result = route(question, closest)
    assert (result.kind, result.request) == ("decline", None)


@pytest.mark.parametrize(
    ("question", "metric", "start", "end", "city", "category"),
    [
        ("Could you pull up last month's net revenue?", "net_revenue", "2026-11-01", "2026-12-01", None, None),
        ("I'd like to know the revenue for Delhi in September 2026", "net_revenue", "2026-09-01", "2026-10-01",
         "Delhi", None),
        ("What's our revenue looking like for this quarter?", "net_revenue", "2026-10-01", "2026-12-16", None,
         None),
        ("How's our return rate looking last quarter?", "return_rate", "2026-07-01", "2026-10-01", None, None),
        ("What was the net revenue generated in Pune last quarter?", "net_revenue", "2026-07-01", "2026-10-01",
         "Pune", None),
        ("How many orders did customers place last month?", "order_count", "2026-11-01", "2026-12-01", None, None),
        ("How much money was refunded to customers last quarter?", "refund_amount", "2026-07-01", "2026-10-01",
         None, None),
        ("Report net revenue for Q2 FY27", "net_revenue", "2026-07-01", "2026-10-01", None, None),
        ("Revenue for the furniture category in Pune last quarter", "net_revenue", "2026-07-01", "2026-10-01",
         "Pune", "Furniture"),
        ("Fetch the number of orders for Delhi in October 2026", "order_count", "2026-10-01", "2026-11-01",
         "Delhi", None),
        ("How much revenue did the Pune shop bring in last month?", "net_revenue", "2026-11-01", "2026-12-01",
         "Pune", None),
        ("I'm trying to find out the AOV for last month", "average_order_value", "2026-11-01", "2026-12-01", None,
         None),
        ("Net revenue in all cities last month", "net_revenue", "2026-11-01", "2026-12-01", None, None),
        ("How much revenue did our stores make last month?", "net_revenue", "2026-11-01", "2026-12-01", None,
         None),
        ("Net revenue for the stores in Pune last month", "net_revenue", "2026-11-01", "2026-12-01", "Pune", None),
        ("Net revenue for the city of Pune last month", "net_revenue", "2026-11-01", "2026-12-01", "Pune", None),
        ("How many units did we sell across all stores last month?", "units_sold", "2026-11-01", "2026-12-01",
         None, None),
    ],
)  # fmt: skip
def test_ordinary_wordings_are_answered(
    question: str, metric: str, start: str, end: str, city: str | None, category: str | None
) -> None:
    assert route(question, metric).request == MetricRequest(
        metric=metric, start=date.fromisoformat(start), end=date.fromisoformat(end), city=city, category=category
    )


@pytest.mark.parametrize(
    "question",
    [
        "Can a UPI payment made this month be refunded in cash?",
        "Is the gross margin target for FY26 set by finance?",
        "Do refunds paid this year need a receipt?",
        "Are items bought in 2025 still refunded?",
        "Can a sale made yesterday be refunded today?",
        "Can I get a UPI payment refunded this month?",
        "Does revenue from 2025 count towards the bonus?",
        "Should refunds paid last month be in the report?",
        "Has the return rate target for FY26 been approved?",
        "Are refunds paid within 30 days?",
    ],
)
@pytest.mark.parametrize("closest", CATALOG)
def test_a_yes_or_no_question_about_a_rule_goes_to_the_documents(question: str, closest: str) -> None:
    assert route(question, closest).kind == "document"


@pytest.mark.parametrize(
    "question",
    [
        "Can you show me net revenue for last month?",
        "Can I see net revenue for last month?",
        "Can we please get the net revenue for last month?",
        "Could you show me net revenue for last month?",
        "Do you have the net revenue for last month?",
    ],
)
def test_a_polite_request_is_still_answered(question: str) -> None:
    assert route(question).request == MetricRequest(
        metric="net_revenue", start=date(2026, 11, 1), end=date(2026, 12, 1)
    )


@pytest.mark.parametrize(
    "question",
    [
        "Can you show me net revenue for Nagpur last month?",
        "Can I see net revenue by city last month?",
        "Could you give me net revenue for the last 7 days?",
        "Can you tell me the net revenue for the last 7 days?",
    ],
)
def test_a_polite_request_that_cannot_be_met_is_still_declined(question: str) -> None:
    assert route(question).kind == "decline"
