"""Generate the Gold tables. The same seed always gives the same rows."""

import random
from collections.abc import Iterator
from dataclasses import astuple, dataclass
from datetime import date, timedelta
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any

import psycopg
from psycopg import sql

from gold.reference import FIRST_DAY, LAST_DAY, PRODUCTS, STORES

SEED = 20261215
SCHEMA = Path(__file__).with_name("schema.sql")
CENT = Decimal("0.01")

RETURN_RATE = {"Electronics": 7, "Home Appliances": 5, "Furniture": 4, "Apparel": 12, "Grocery": 1, "Toys": 5}
REASONS = ("damaged", "wrong item", "changed mind", "not as described", "size or fit")


@dataclass(frozen=True)
class OrderLine:
    order_id: int
    line_number: int
    order_date: date
    store_key: int
    product_key: int
    customer_key: int
    channel: str
    quantity: int
    gross_amount: Decimal
    discount_amount: Decimal
    cost_amount: Decimal


@dataclass(frozen=True)
class Return:
    order_id: int
    line_number: int
    return_date: date
    quantity_returned: int
    refund_amount: Decimal
    reason: str


@dataclass(frozen=True)
class GoldData:
    order_lines: list[OrderLine]
    returns: list[Return]


def _orders_on(day: date, rng: random.Random) -> int:
    count = 10 + rng.randrange(7)
    if day.weekday() >= 5:
        count += 5
    if day.month in (10, 11):  # festive season
        count += 9
    return count + (3 if day.year == 2026 else 0)


def _money(value: Decimal) -> Decimal:
    return value.quantize(CENT, rounding=ROUND_HALF_UP)


def generate(seed: int = SEED) -> GoldData:
    rng = random.Random(seed)
    lines: list[OrderLine] = []
    returns: list[Return] = []
    order_id = 700_000
    day = FIRST_DAY
    weights = [store.weight for store in STORES]
    while day <= LAST_DAY:
        for _ in range(_orders_on(day, rng)):
            order_id += 1
            store = rng.choices(STORES, weights)[0]
            channel = "online" if rng.randrange(100) < 35 else "store"
            customer = rng.randrange(1, 4001)
            basket = rng.sample(PRODUCTS, rng.choices((1, 2, 3, 4), (50, 28, 15, 7))[0])
            for number, product in enumerate(basket, 1):
                quantity = rng.choices((1, 2, 3), (78, 16, 6))[0]
                gross = product.list_price * quantity
                discount = _money(gross * rng.choice((0, 0, 0, 5, 10, 15, 20)) / 100)
                lines.append(
                    OrderLine(order_id, number, day, store.key, product.key, customer, channel, quantity,
                              _money(gross), discount, _money(product.unit_cost * quantity))
                )  # fmt: skip
                if rng.randrange(100) < RETURN_RATE[product.category]:
                    returned = rng.randint(1, quantity)
                    returned_on = day + timedelta(days=rng.randint(1, 14))
                    refund = _money((gross - discount) * returned / quantity)
                    if returned_on <= LAST_DAY:
                        returns.append(
                            Return(order_id, number, returned_on, returned, refund, rng.choice(REASONS))
                        )
        day += timedelta(days=1)
    return GoldData(lines, returns)


def _copy(connection: psycopg.Connection[Any], table: str, rows: Iterator[tuple[Any, ...]]) -> None:
    query = sql.SQL("COPY {} FROM STDIN").format(sql.Identifier(*table.split(".")))
    with connection.cursor().copy(query) as copy:
        for row in rows:
            copy.write_row(row)


def load(connection: psycopg.Connection[Any], data: GoldData | None = None) -> dict[str, int]:
    """Replace every Gold row in one transaction, so that readers never see half a load."""
    data = data or generate()
    with connection.transaction():
        connection.execute(SCHEMA.read_text(encoding="utf-8").encode())
        connection.execute("TRUNCATE gold.fact_return, gold.fact_order_line, gold.dim_product, gold.dim_store")
        _copy(
            connection,
            "gold.dim_store",
            (
                (store.key, store.code, store.name, store.city, store.state, store.region, store.opened_on)
                for store in STORES
            ),
        )
        _copy(connection, "gold.dim_product", (astuple(product) for product in PRODUCTS))
        _copy(connection, "gold.fact_order_line", (astuple(line) for line in data.order_lines))
        _copy(connection, "gold.fact_return", (astuple(item) for item in data.returns))
    connection.execute("ANALYZE gold.dim_store, gold.dim_product, gold.fact_order_line, gold.fact_return")
    connection.commit()
    return {
        "stores": len(STORES),
        "products": len(PRODUCTS),
        "order_lines": len(data.order_lines),
        "returns": len(data.returns),
    }
