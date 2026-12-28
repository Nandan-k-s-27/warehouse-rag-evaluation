"""A period that the data covers only in part must not be presented as the whole period."""

from datetime import date
from decimal import Decimal
from typing import Any

import pytest

from answers.metrics import MetricError, MetricRequest, MetricResult, run_metric

ORDERS = (date(2025, 1, 1), date(2026, 12, 14))
RETURNS = (date(2025, 1, 4), date(2026, 12, 14))


class _Connection:
    def __init__(self) -> None:
        self._row: dict[str, Any] = {}

    def cursor(self, **_: Any) -> "_Connection":
        return self

    def __enter__(self) -> "_Connection":
        return self

    def __exit__(self, *_: object) -> None:
        pass

    def execute(self, sql: Any, params: Any = None) -> "_Connection":
        text = sql.decode() if isinstance(sql, bytes) else sql
        if params is not None:
            self._row = {"value": Decimal(1)}
        else:
            first, last = RETURNS if "return_date" in text else ORDERS
            self._row = {"first": first, "last": last}
        return self

    def fetchone(self) -> dict[str, Any]:
        return self._row


def _run(metric: str, start: date, end: date) -> MetricResult:
    request = MetricRequest(metric=metric, start=start, end=end)
    result = run_metric(_Connection(), request, {"staff"})  # type: ignore[arg-type]
    assert (result.request, result.value) == (request, Decimal(1))
    return result


@pytest.mark.parametrize(
    ("metric", "start", "end", "covered"),
    [
        ("net_revenue", date(2024, 4, 1), date(2025, 4, 1), "1 January 2025 to 31 March 2025"),
        ("net_revenue", date(2026, 12, 1), date(2026, 12, 16), "1 December 2026 to 14 December 2026"),
        ("refund_amount", date(2024, 4, 1), date(2025, 4, 1), "1 January 2025 to 31 March 2025"),
        ("net_revenue", date(2024, 1, 1), date(2028, 1, 1), "1 January 2025 to 14 December 2026"),
    ],
)
def test_a_partly_covered_period_says_so(metric: str, start: date, end: date, covered: str) -> None:
    sentence = _run(metric, start, end).sentence()
    assert sentence.endswith(f" The data covers only {covered} of this period.")


@pytest.mark.parametrize(
    ("metric", "start", "end"),
    [
        ("net_revenue", date(2025, 1, 1), date(2026, 12, 15)),
        ("net_revenue", date(2026, 7, 1), date(2026, 10, 1)),
        ("refund_amount", date(2025, 1, 1), date(2026, 1, 1)),  # the first return is later than the first order
    ],
)
def test_a_covered_period_has_no_extra_sentence(metric: str, start: date, end: date) -> None:
    assert "covers" not in _run(metric, start, end).sentence()


def test_refunds_before_the_first_return_are_still_refused() -> None:
    with pytest.raises(MetricError, match="no returns for that period"):
        _run("refund_amount", date(2025, 1, 1), date(2025, 1, 4))
