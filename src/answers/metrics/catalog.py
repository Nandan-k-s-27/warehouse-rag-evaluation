"""Load the metric files and run one metric."""

from collections.abc import Collection, Mapping
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import ROUND_HALF_UP, Decimal
from importlib.resources import files
from typing import Any, Literal, Self

import psycopg
import yaml
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool
from pydantic import BaseModel, ConfigDict, model_validator

Unit = Literal["inr", "percent", "count"]

CITIES = (
    "Pune", "Mumbai", "Bengaluru", "Delhi", "Hyderabad", "Chennai", "Kolkata", "Ahmedabad", "Jaipur",
)  # fmt: skip
CATEGORIES = ("Electronics", "Home Appliances", "Furniture", "Apparel", "Grocery", "Toys")
_TWO_PLACES = Decimal("0.01")
_ZERO_TWO_PLACES = Decimal("0.00")
_WHOLE = Decimal("1")


class MetricError(Exception):
    """The request cannot be answered. The message is safe to show to the user."""


class Metric(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    title: str
    unit: Unit
    allowed_roles: tuple[str, ...]
    phrases: tuple[str, ...]
    description: str
    sql: str

    @property
    def summary(self) -> str:
        """What the local router compares a question with."""
        return f"{self.title}\n{', '.join(self.phrases)}\n{self.description}"


class MetricRequest(BaseModel):
    """Which metric, for which period. `end` is excluded, so that periods never overlap."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    metric: str
    start: date
    end: date
    city: str | None = None
    category: str | None = None

    @model_validator(mode="after")
    def _known_values(self) -> Self:
        if self.metric not in CATALOG:
            raise ValueError(f"unknown metric: {self.metric}")
        if self.start >= self.end:
            raise ValueError("start must be before end")
        if self.city is not None and self.city not in CITIES:
            raise ValueError(f"no store in {self.city}")
        if self.category is not None and self.category not in CATEGORIES:
            raise ValueError(f"unknown category: {self.category}")
        return self


@dataclass(frozen=True)
class MetricResult:
    request: MetricRequest
    value: Decimal
    unit: Unit
    sql: str
    covered: tuple[date, date] | None = None  # the first and last day that have data

    def sentence(self) -> str:
        metric = CATALOG[self.request.metric]
        place = f" in {self.request.city}" if self.request.city else " in all cities"
        category = f" for {self.request.category}" if self.request.category else ""
        last_day = self.request.end - timedelta(days=1)
        period = f"from {_day(self.request.start)} to {_day(last_day)}"
        sentence = f"{metric.title}{category}{place} {period}: {format_value(self.value, self.unit)}."
        if self.covered:
            first, last = self.covered
            if self.request.start < first or last_day > last:
                start, end = max(self.request.start, first), min(last_day, last)
                sentence += f" The data covers only {_day(start)} to {_day(end)} of this period."
        return sentence


def _day(value: date) -> str:
    return f"{value.day} {value:%B %Y}"


def _indian_grouping(whole: str) -> str:
    """12345678 becomes 1,23,45,678."""
    head, tail = whole[:-3], whole[-3:]
    groups: list[str] = []
    while head:
        groups.insert(0, head[-2:])
        head = head[:-2]
    return ",".join([*groups, tail])


def format_value(value: Decimal, unit: Unit) -> str:
    """Format a finite metric value using ROUND_HALF_UP (matching Postgres ROUND) before checking sign."""
    if not value.is_finite():
        raise ValueError(f"metric value must be finite, got {value!r}")
    if unit == "percent":
        rounded = value.quantize(_TWO_PLACES, rounding=ROUND_HALF_UP)
        if rounded == 0:
            rounded = _ZERO_TWO_PLACES
        return f"{rounded:.2f}%"
    if unit == "inr":
        rounded = value.quantize(_TWO_PLACES, rounding=ROUND_HALF_UP)
        sign = "-" if rounded < 0 else ""
        whole, cents = f"{abs(rounded):.2f}".split(".")
        return f"{sign}INR {_indian_grouping(whole)}.{cents}"
    rounded = value.quantize(_WHOLE, rounding=ROUND_HALF_UP)
    sign = "-" if rounded < 0 else ""
    return sign + _indian_grouping(f"{abs(rounded):.0f}")


def _load() -> Mapping[str, Metric]:
    catalog: dict[str, Metric] = {}
    for file in sorted(files(__package__).iterdir(), key=lambda item: item.name):
        if file.name.endswith(".sql"):
            header, sql = file.read_text(encoding="utf-8").removeprefix("/*").split("*/", 1)
            metric = Metric(sql=sql.strip(), **yaml.safe_load(header))
            if file.name != f"{metric.name}.sql":
                raise ValueError(f"{file.name} describes the metric {metric.name}")
            catalog[metric.name] = metric
    return catalog


CATALOG: Mapping[str, Metric] = _load()


def run_metric(
    connection: psycopg.Connection[Any], request: MetricRequest, roles: Collection[str]
) -> MetricResult:
    """Run one metric query on `connection`.

    Empty slices within the covered date range return ``0`` for additive and count metrics
    (via ``COALESCE(..., 0)``), whereas ratio metrics return SQL ``NULL`` (via ``NULLIF(..., 0)``)
    and raise ``MetricError``.
    """
    metric = CATALOG[request.metric]
    if not set(metric.allowed_roles) & set(roles):
        raise MetricError(f"Your role may not read the metric '{metric.title}'.")
    parameters = request.model_dump(exclude={"metric"})
    orders_sql = "SELECT MIN(order_date) AS first, MAX(order_date) AS last FROM gold.fact_order_line"
    if request.metric == "refund_amount":
        coverage_sql = "SELECT MIN(return_date) AS first, MAX(return_date) AS last FROM gold.fact_return"
        empty_message = "The warehouse holds no returns yet."
        outside_message = "The warehouse has no returns for that period."
    else:
        coverage_sql = orders_sql
        empty_message = "The warehouse holds no orders yet."
        outside_message = "The warehouse has no orders for that period."
    with connection.cursor(row_factory=dict_row) as cursor:
        coverage = cursor.execute(coverage_sql).fetchone()
        if coverage is None or coverage["first"] is None:
            raise MetricError(empty_message)
        if request.end <= coverage["first"] or request.start > coverage["last"]:
            raise MetricError(
                f"{outside_message} It covers {_day(coverage['first'])} to {_day(coverage['last'])}."
            )
        if coverage_sql != orders_sql:
            # Returns start some days after the first sale, so only the orders show which days have data.
            coverage = cursor.execute(orders_sql).fetchone()
        row = cursor.execute(metric.sql.encode(), parameters).fetchone()
    if row is None or row["value"] is None:
        raise MetricError("There were no orders that match, so the metric has no value.")
    covered = (coverage["first"], coverage["last"]) if coverage and coverage["first"] else None
    return MetricResult(request, Decimal(row["value"]), metric.unit, metric.sql, covered)


def run_metric_readonly(
    pool: ConnectionPool[psycopg.Connection[Any]], request: MetricRequest, roles: Collection[str]
) -> MetricResult:
    """Run one metric inside an explicit read-only transaction."""
    with pool.connection() as connection, connection.transaction():
        connection.execute("SET TRANSACTION READ ONLY")
        return run_metric(connection, request, roles)
