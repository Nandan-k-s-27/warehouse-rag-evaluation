"""Regressions found by the audit of the guards, the settings and the order of the checks."""

import random
from datetime import date
from typing import Any
from unittest.mock import MagicMock

import pytest
from pydantic import ValidationError

from answers.config import Settings
from answers.domain import User
from answers.guards import InputRejected, PersonalDataCheck, _join_grouped
from answers.limits import Limits
from answers.service import AnswerService

AADHAAR = ("2345", "6789", "0124")
CARD = ("4111", "1111", "1111", "1111")
PAN = ("ABCPD", "1234", "F")
PHONE = ("98200", "00101")
SEPARATORS = ["_", ",", "/", "(", ")", "\u2013", "\u2014", "|", ":", "\u00b7"]


@pytest.fixture(scope="module")
def check() -> PersonalDataCheck:
    return PersonalDataCheck()


@pytest.mark.parametrize(
    "text",
    [
        "net revenue 2025-10-01 - 2025-11-30",
        "net revenue 2025-10-01 2025-11-30",
        "net revenue 2025-10-01 to 2025-11-30",
        *(f"net revenue 2025-{month:02d}-01 - 2025-{month:02d}-28" for month in range(1, 13)),
    ],
)
def test_iso_dates_are_not_identity_numbers(check: PersonalDataCheck, text: str) -> None:
    assert check.find(text) == set()


@pytest.mark.parametrize(
    "text",
    [
        "2025-10-01 2345 6789 0124",
        "2345 6789 0124 2025-10-01",
        "2025-10-01 - 2345-6789-0124 - 2025-11-30",
        "2025-10-01 234567890124",
        "2025-10-01, 2345_6789_0124",
    ],
)
def test_an_aadhaar_next_to_a_date_is_found(check: PersonalDataCheck, text: str) -> None:
    assert "IN_AADHAAR" in check.find(text)


@pytest.mark.parametrize("separator", SEPARATORS)
@pytest.mark.parametrize(("groups", "kind"), [(AADHAAR, "IN_AADHAAR"), (CARD, "CREDIT_CARD"), (PAN, "IN_PAN")])
def test_identity_numbers_with_other_separators(
    check: PersonalDataCheck, separator: str, groups: tuple[str, ...], kind: str
) -> None:
    assert kind in check.find(f"my number is {separator.join(groups)} ok")
    assert kind in check.find(f"my number is {f' {separator} '.join(groups)} ok")


@pytest.mark.parametrize("separator", ["_", ",", "(", "|"])
def test_phone_numbers_with_other_separators(check: PersonalDataCheck, separator: str) -> None:
    assert "PHONE_NUMBER" in check.find(f"call {separator.join(PHONE)} now")


@pytest.mark.parametrize(
    "text",
    [
        "Compare net revenue for 2024, 2025, 2026",
        "Compare 2023/2024/2025/2026",
        "Limits are 75000, 90000 and 120000 rupees",
        "INR 38,74,513.55 and INR 1,23,45,678.00 (2025/2026)",
        "Stores 1001, 1002, 1003 sold 4500 units",
    ],
)
def test_lists_and_amounts_are_not_personal_data(check: PersonalDataCheck, text: str) -> None:
    assert check.find(text) == set()


@pytest.mark.parametrize(
    "text", ["ID: 9820000101", "id 9820000101", "Ticket #9820000101", "ticket no. 9820000101"]
)
def test_a_phone_number_labelled_as_id_or_ticket_is_found(check: PersonalDataCheck, text: str) -> None:
    assert "PHONE_NUMBER" in check.find(text)


@pytest.mark.parametrize(
    "text",
    ["order id 9820000101", "Order ID: 9820000101", "order #9820000101", "transaction id: 9820000101"],
)
def test_an_order_number_is_not_a_phone_number(check: PersonalDataCheck, text: str) -> None:
    assert "PHONE_NUMBER" not in check.find(text)


@pytest.mark.parametrize(
    "text",
    [
        "targets were 3800, 8000, 4100 rupees",
        "targets were 3800/8000/4100 rupees",
        "targets were 3800 | 8000 | 4100 rupees",
        "targets were 3800;8000;4100 rupees",
        "INR 75000,90000",
        "prices 65000,85000",
        "70000|80000|90000",
        "75000 (12000)",
    ],
)
def test_the_audited_lists_are_not_personal_data(check: PersonalDataCheck, text: str) -> None:
    assert check.find(text) == set()


@pytest.mark.parametrize(("digits", "step"), [(4, 100), (5, 1000)])
def test_round_amounts_are_never_joined(digits: int, step: int) -> None:
    """Some such lists look like a phone number to Presidio itself. Joining must not add to them."""
    chance = random.Random(digits)
    separators = [", ", "; ", ",", ";", "/", "|", " / ", " | ", " (", "_", ":", " - \u2013 "]
    for _ in range(3000):
        count = chance.randint(2, 5)
        amounts = [str(chance.randrange(10 ** (digits - 1), 10**digits, step)) for _ in range(count)]
        text = f"card amounts were {chance.choice(separators).join(amounts)} rupees"
        assert _join_grouped(text) == text


@pytest.mark.parametrize(
    "text",
    [
        "Why were refunds 61234,75890 rupees in the two stores?",
        "Store targets were 81250 | 92480 rupees",
        "Compare sales of 72340 (81275) units",
        "targets 85250,91750",
        "Is 4999,7999,2499 within the refund limit?",
        "No. of units: 61234,75890",
        "What is the number of units for 61234,75890?",
        "What was the number of orders: 4999/7999/2499?",
    ],
)
def test_amounts_with_no_word_for_a_number_are_not_joined(check: PersonalDataCheck, text: str) -> None:
    assert check.find(text) == set()


@pytest.mark.parametrize("word", ["call", "Phone", "ph", "tel", "cell", "mob", "WhatsApp", "contact no."])
def test_a_word_for_a_number_allows_the_join(check: PersonalDataCheck, word: str) -> None:
    assert "PHONE_NUMBER" in check.find(f"{word} {','.join(PHONE)}")


def test_an_underscore_needs_no_word(check: PersonalDataCheck) -> None:
    assert "PHONE_NUMBER" in check.find("_".join(PHONE))
    assert "IN_AADHAAR" in check.find("_".join(AADHAAR))
    assert "IN_AADHAAR" in check.find(f"aadhar {'/'.join(AADHAAR)}")


def test_a_list_with_commas_is_not_joined(check: PersonalDataCheck) -> None:
    assert check.find("counts were 2345, 6789, 0124") == set()


@pytest.mark.parametrize(
    "text",
    [
        "my aadhaar is 2001-12-05 0003",
        "my aadhaar is 2001-12-05-0003",
        "my aadhaar is 2355 2001-12-05",
    ],
)
def test_digits_that_look_like_a_date_and_a_group_stay_an_aadhaar(check: PersonalDataCheck, text: str) -> None:
    assert "IN_AADHAAR" in check.find(text)


class _Recorder(PersonalDataCheck):
    def __init__(self) -> None:
        super().__init__()
        self.scanned: list[str] = []

    def find(self, text: str) -> set[str]:
        self.scanned.append(text)
        return super().find(text)


def _service(personal_data: PersonalDataCheck, max_chars: int = 500) -> AnswerService:
    return AnswerService(
        pool=MagicMock(),
        searcher=MagicMock(),
        embedder=MagicMock(),
        reranker=MagicMock(),
        router=MagicMock(),
        answerer=MagicMock(),
        limits=MagicMock(spec=Limits),
        max_question_chars=max_chars,
        personal_data=personal_data,
    )


def _ask(service: AnswerService, question: str) -> Any:
    return service.ask(question, User("a", frozenset({"staff"})), date(2026, 12, 15))


@pytest.mark.parametrize("question", ["\ufdfa" * 4000, "x" * 501, f"{'-'.join(CARD)} {'x' * 500}"])
def test_an_over_length_question_is_never_scanned(question: str) -> None:
    recorder = _Recorder()
    with pytest.raises(InputRejected, match="under 500 characters"):
        _ask(_service(recorder), question)
    assert recorder.scanned == []


@pytest.mark.parametrize(
    "question",
    [
        "4111\x001111\x001111\x001111",
        "41\u200b11 1111\u200e 1111 1111",
        "4111\u200c1111\u200c1111\u200c1111",
        f"card{chr(32) * 600}4111 1111 1111 1111",
    ],
)
def test_cleaning_does_not_let_a_card_number_pass(check: PersonalDataCheck, question: str) -> None:
    with pytest.raises(InputRejected, match="identity or card"):
        _ask(_service(check), question)


def test_the_business_timezone_is_indian_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANSWERS_BUSINESS_TZ", raising=False)
    assert Settings(_env_file=None).tz().key == "Asia/Kolkata"
    assert Limits(MagicMock(), 1, 1.0)._tz.key == "Asia/Kolkata"


def test_the_question_length_is_capped_at_4000() -> None:
    assert Settings(_env_file=None, max_question_chars=4000).max_question_chars == 4000
    with pytest.raises(ValidationError):
        Settings(_env_file=None, max_question_chars=4001)
