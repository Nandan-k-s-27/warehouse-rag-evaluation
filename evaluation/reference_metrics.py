"""Work out every metric in plain Python, without the SQL files, so that the two can check each other."""

from collections.abc import Callable
from decimal import ROUND_HALF_UP, Decimal

from answers.metrics import MetricRequest
from gold.generate import GoldData, OrderLine, Return
from gold.reference import PRODUCTS, STORES

CITY = {store.key: store.city for store in STORES}
CATEGORY = {product.key: product.category for product in PRODUCTS}
CENT = Decimal("0.01")


def reference_value(data: GoldData, request: MetricRequest) -> Decimal:
    def matches(line: OrderLine) -> bool:
        return request.city in (None, CITY[line.store_key]) and request.category in (
            None,
            CATEGORY[line.product_key],
        )

    returned: dict[tuple[int, int], Return] = {(r.order_id, r.line_number): r for r in data.returns}
    chosen = [line for line in data.order_lines if matches(line)]
    lines = [line for line in chosen if request.start <= line.order_date < request.end]
    back = [returned[key] for line in lines if (key := (line.order_id, line.line_number)) in returned]

    gross = sum((line.gross_amount for line in lines), Decimal(0))
    net_of_discount = gross - sum((line.discount_amount for line in lines), Decimal(0))
    orders = len({line.order_id for line in lines})
    units = sum(line.quantity for line in lines)

    def refunds_in_period() -> Decimal:
        candidates = (returned.get((line.order_id, line.line_number)) for line in chosen)
        amounts = (r.refund_amount for r in candidates if r and request.start <= r.return_date < request.end)
        return sum(amounts, Decimal(0))

    def rounded(value: Decimal) -> Decimal:
        return value.quantize(CENT, rounding=ROUND_HALF_UP)

    def ratio(numerator: Decimal, denominator: Decimal | int, metric: str) -> Decimal:
        if not denominator:
            raise ValueError(f"{metric} has no matching rows for the period")
        return rounded(numerator / denominator)

    calculations: dict[str, Callable[[], Decimal]] = {
        "gross_sales": lambda: gross,
        "net_revenue": lambda: net_of_discount - sum((r.refund_amount for r in back), Decimal(0)),
        "order_count": lambda: Decimal(orders),
        "units_sold": lambda: Decimal(units),
        "average_order_value": lambda: ratio(net_of_discount, orders, "average_order_value"),
        "return_rate": lambda: ratio(Decimal(100 * sum(r.quantity_returned for r in back)), units, "return_rate"),
        "refund_amount": refunds_in_period,
        "gross_margin_percent": lambda: ratio(
            100 * (net_of_discount - sum((line.cost_amount for line in lines), Decimal(0))),
            net_of_discount,
            "gross_margin_percent",
        ),
        "active_customers": lambda: Decimal(len({line.customer_key for line in lines})),
    }
    return calculations[request.metric]()
