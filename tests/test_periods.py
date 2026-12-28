from datetime import date

import pytest

from answers.periods import names_part_of_period, parse_period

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


@pytest.mark.parametrize(
    "words",
    [
        "before March 2026",
        "after March 2026",
        "until March 2026",
        "excluding December 2025",
        "for the first 10 days of March 2026",
        "in the first week of March 2026",
        "at the end of March 2026",
        "in week 2 of March 2026",
        "on weekends in March 2026",
        "the day before yesterday",
        "in Q1 last year",
        "in the first half of last year",
        "in March last year",
        "from March 2026 onwards",
        "in March 2026 and earlier",
        "last month excluding weekends",
    ],
)
def test_does_not_read_part_of_a_period_as_the_whole(words: str) -> None:
    question = f"net revenue {words}"
    assert parse_period(question, TODAY) is None
    assert names_part_of_period(question, TODAY)


@pytest.mark.parametrize(
    "question",
    [
        "gross sales before discounts in March 2026",
        "net revenue after refunds last month",
        "net revenue from March 2026 until May 2026",
    ],
)
def test_qualifier_words_elsewhere_keep_the_period(question: str) -> None:
    assert parse_period(question, TODAY) is not None
    assert not names_part_of_period(question, TODAY)


@pytest.mark.parametrize(
    "words",
    [
        # A range whose first end has no year
        "for March to May 2026",
        "from 1 March to 15 April 2026",
        "from May to June 2026",
        "for March and April 2026",
        # Quarters and halves written in other orders
        "in Q1 and Q2 FY27",
        "in Q1-Q2 FY27",
        "in FY27 Q2",
        "in H1 FY27",
        "in 2025 Q1",
        "in quarter 1 FY27",
        "in the 2nd quarter FY27",
        "in the FY27 second half",
        # Phrases built on another period
        "for the same quarter last year",
        "for the last quarter of 2026",
        "for the last month of 2025",
        "last month compared with the month before",
        "for last year to date",
        # A month with a year that the parser cannot read
        "in March '25",
        "in March 25",
        "for Mar-25",
        "in March of 2025",
        "in March 1999",
    ],
)
def test_every_date_word_must_be_part_of_the_period(words: str) -> None:
    question = f"net revenue {words}"
    assert parse_period(question, TODAY) is None
    assert names_part_of_period(question, TODAY)


@pytest.mark.parametrize(
    ("question", "start", "end"),
    [
        ("Net revenue for the month of March 2026", "2026-03-01", "2026-04-01"),
        ("May I see net revenue for March 2026?", "2026-03-01", "2026-04-01"),
        ("net revenue may not be final, show it for last month", "2026-11-01", "2026-12-01"),
        ("revenue year to date", "2026-01-01", "2026-12-16"),
        ("revenue quarter to date", "2026-10-01", "2026-12-16"),
    ],
)
def test_date_words_that_are_read_or_are_not_dates(question: str, start: str, end: str) -> None:
    assert parse_period(question, TODAY) == (date.fromisoformat(start), date.fromisoformat(end))
