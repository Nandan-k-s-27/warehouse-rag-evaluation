from datetime import date

import pytest

from answers.periods import parse_period

TODAY = date(2026, 12, 15)  # a Tuesday


@pytest.mark.parametrize(
    ("question", "start", "end"),
    [
        ("revenue last quarter", "2026-07-01", "2026-10-01"),
        ("revenue this quarter", "2026-10-01", "2026-12-16"),
        ("revenue last month", "2026-11-01", "2026-12-01"),
        ("revenue this year", "2026-01-01", "2026-12-16"),
        ("revenue last year", "2025-01-01", "2026-01-01"),
        ("revenue last financial year", "2025-04-01", "2026-04-01"),
        ("revenue last week", "2026-12-07", "2026-12-14"),
        ("revenue yesterday", "2026-12-14", "2026-12-15"),
        ("revenue in Q2 FY27", "2026-07-01", "2026-10-01"),
        ("revenue in Q4 FY2027", "2027-01-01", "2027-04-01"),
        ("revenue in Q3 2026", "2026-07-01", "2026-10-01"),
        ("revenue in FY26", "2025-04-01", "2026-04-01"),
        ("revenue in the first half of 2026", "2026-01-01", "2026-07-01"),
        ("revenue in the second half of FY26", "2025-10-01", "2026-04-01"),
        ("revenue in October 2026", "2026-10-01", "2026-11-01"),
        ("revenue in October", "2026-10-01", "2026-11-01"),
        ("revenue from November 2025 to January 2026", "2025-11-01", "2026-02-01"),
        ("revenue between 1 March 2026 and 15 April 2026", "2026-03-01", "2026-04-16"),
        ("revenue from 2026-03-01 to 2026-03-31", "2026-03-01", "2026-04-01"),
        ("revenue on 3rd March 2026", "2026-03-03", "2026-03-04"),
        ("revenue in 2025", "2025-01-01", "2026-01-01"),
        ("revenue since April", "2026-04-01", "2026-12-16"),
        ("revenue since 1 April 2026", "2026-04-01", "2026-12-16"),
        ("revenue since 2025", "2025-01-01", "2026-12-16"),
        ("revenue fiscal year to date", "2026-04-01", "2026-12-16"),
        ("revenue financial year to date", "2026-04-01", "2026-12-16"),
        ("revenue in FY2026-27", "2026-04-01", "2027-04-01"),
        ("revenue in FY25-26", "2025-04-01", "2026-04-01"),
        ("revenue in FY2026\u201327", "2026-04-01", "2027-04-01"),
        ("revenue in FY2026/27", "2026-04-01", "2027-04-01"),
        ("revenue in Q2 FY2026-27", "2026-07-01", "2026-10-01"),
        ("revenue in second half of FY25-26", "2025-10-01", "2026-04-01"),
        ("revenue in Q2 FY2000", "1999-07-01", "1999-10-01"),
        ("revenue 1st to 15th April 2026", "2026-04-01", "2026-04-16"),
        ("revenue 1\u201315 April 2026", "2026-04-01", "2026-04-16"),
        ("revenue between Jan 2026 and 15 Feb 2026", "2026-01-01", "2026-02-16"),
        ("revenue from March 2026 to 15 April 2026", "2026-03-01", "2026-04-16"),
        ("revenue on April 15, 2026", "2026-04-15", "2026-04-16"),
    ],
)
def test_understands(question: str, start: str, end: str) -> None:
    assert parse_period(question, TODAY) == (date.fromisoformat(start), date.fromisoformat(end))


@pytest.mark.parametrize(
    "question",
    [
        "What is net revenue?",
        "You may ask about revenue",  # a verb, not a month
        "bought in April and returned in May",  # which one?
        "revenue on 31 February 2026",
        "from 5 May 2026 to 1 May 2026",
        "INV-2026-04-15",
        "today vs yesterday",
        "Q1 2026 and Q2 2026",
        "FY26 vs FY27",
        "2025 and 2026",
        "Jan 2026 vs Mar 2026",
        "compare sales on 1 Jan 2026 and 5 Jan 2026",
        "in Jan 2026 and last month",
    ],
)
def test_gives_up_rather_than_guess(question: str) -> None:
    assert parse_period(question, TODAY) is None


def test_quarter_and_month_cross_the_year() -> None:
    january = date(2026, 1, 10)
    assert parse_period("last quarter", january) == (date(2025, 10, 1), date(2026, 1, 1))
    assert parse_period("last month", january) == (date(2025, 12, 1), date(2026, 1, 1))
    assert parse_period("in November", january) == (date(2025, 11, 1), date(2025, 12, 1))
