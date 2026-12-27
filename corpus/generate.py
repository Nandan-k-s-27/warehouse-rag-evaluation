"""Write the documents that follow a template: part notes, store sheets, table and metric descriptions.

Run `uv run python -m corpus.generate` after a change to the stores, the Gold tables or the metrics.
"""

from collections.abc import Iterator
from pathlib import Path

import yaml

from answers.metrics import CATALOG
from gold.reference import STORES

DOCUMENTS = Path(__file__).with_name("documents")

# old part, new part, supplier, appliance, reason, change needed, price in INR, lead time in days, date
PARTS = (
    ("KX-4471", "KX-4482", "Kitchera", "mixer grinder", "the coupler wore out early", "none", 185, 6, "2026-05-11"),
    ("KX-4417", "KX-4428", "Kitchera", "mixer grinder", "the blade nut changed to a metric thread", "a new spanner", 240, 9, "2026-02-16"),
    ("KX-4410", "KX-4411", "Kitchera", "mixer grinder", "the jar gasket contained a plasticiser that is now banned", "none", 95, 4, "2025-11-03"),
    ("KX-5120", "KX-5126", "Kitchera", "air fryer", "the heating element failed in low voltage areas", "new firmware 2.4", 1150, 12, "2026-07-20"),
    ("KX-5102", "KX-5108", "Kitchera", "air fryer", "the basket coating peeled", "none", 690, 7, "2026-03-09"),
    ("KX-6033", "KX-6040", "Sweepwell", "robot vacuum", "the old battery cell went out of production", "a new charging dock", 2890, 18, "2026-08-31"),
    ("KX-6030", "KX-6031", "Sweepwell", "robot vacuum", "the side brush lost its bristles", "none", 160, 5, "2025-09-22"),
    ("KX-6303", "KX-6311", "Sweepwell", "robot vacuum", "the lidar cover scratched easily", "calibration after fitting", 780, 14, "2026-06-15"),
    ("KX-7219", "KX-7225", "Neerja", "water purifier", "the filter clogged in hard water", "none", 1320, 8, "2026-04-27"),
    ("KX-7291", "KX-7299", "Neerja", "water purifier", "the UV lamp driver overheated", "a new cable set", 1740, 15, "2026-09-14"),
    ("KX-8804", "KX-8815", "Vistar", "43-inch smart TV", "the power board hummed", "none", 3450, 21, "2026-01-19"),
    ("KX-8840", "KX-8842", "Vistar", "43-inch smart TV", "the wall mount screw was too short", "none", 70, 3, "2025-12-08"),
)  # fmt: skip

# manager on duty phone extension, parking spaces, floors, floor area in square feet, nearest transit, special service
STORE_FACTS = {
    "PNQ-01": (118, 24, 2, 14500, "Vanaz metro station", "a furniture assembly demonstration on Saturdays"),
    "PNQ-02": (121, 40, 1, 11200, "Ramwadi metro station", "a repair desk for small appliances"),
    "BOM-01": (204, 12, 3, 19800, "Andheri railway station", "same-day tailoring for apparel"),
    "BOM-02": (207, 60, 2, 16400, "Lower Parel railway station", "a personal shopping service by appointment"),
    "BLR-01": (311, 18, 3, 17300, "Indiranagar metro station", "a try-out room for headphones and speakers"),
    "BLR-02": (316, 85, 1, 15900, "Kadugodi metro station", "charging points for electric cars"),
    "DEL-01": (402, 55, 2, 18600, "Malviya Nagar metro station", "a gift wrapping counter all year"),
    "HYD-01": (503, 70, 2, 17100, "Raidurg metro station", "a children's play corner"),
    "MAA-01": (605, 30, 2, 13800, "Velachery railway station", "a grocery home delivery round every evening"),
    "CCU-01": (702, 15, 2, 12600, "Karunamoyee metro station", "a tea tasting counter"),
    "AMD-01": (804, 48, 1, 10900, "Thaltej metro station", "a saree draping service"),
    "JAI-01": (905, 35, 1, 9700, "Jagatpura railway station", "an evening market of local crafts on Fridays"),
}

TABLES = {
    "fact_order_line": (
        "Order lines",
        "One row for every product on an order. Use it for sales, units, discounts and cost.",
        {
            "order_id, line_number": "Together they identify a row.",
            "order_date": "The day the customer placed the order, in Indian time. Reports use this date.",
            "gross_amount": "Quantity multiplied by the list price, before any discount.",
            "discount_amount": "Every reduction on the line, including coupons and price matches.",
            "cost_amount": "What we paid for the goods. Only finance and store managers see figures built on it.",
            "channel": "'store' for the till and 'online' for the app and the website.",
        },
    ),
    "fact_return": (
        "Returns",
        "One row for each order line that came back, fully or in part. A line can be returned once.",
        {
            "return_date": "The day the item reached the store. It can fall in a later month than the order.",
            "quantity_returned": "Never more than the quantity that was sold.",
            "refund_amount": "Money paid back, after the discount that the customer had received.",
            "reason": "One of: damaged, wrong item, changed mind, not as described, size or fit.",
        },
    ),
    "dim_store": (
        "Stores",
        "One row for each of the twelve stores. Online orders belong to the store that ships them.",
        {
            "store_code": "City code and number, for example PNQ-01.",
            "city": "The city used by the city filter of every metric.",
            "region": "West, South, North or East.",
            "opened_on": "First trading day.",
        },
    ),
    "dim_product": (
        "Products",
        "One row for each product. Prices are current; the price that was charged is in the order lines.",
        {
            "sku": "Stock number. The first two letters show the category, for example EL for electronics.",
            "category": "Electronics, Home Appliances, Furniture, Apparel, Grocery or Toys.",
            "list_price": "Current price in INR with tax.",
            "unit_cost": "Current purchase cost in INR.",
        },
    ),
}


def _document(source_id: str, title: str, owner: str, roles: str, valid_from: str, body: str) -> tuple[str, str]:
    title_line = yaml.safe_dump({"title": title}, allow_unicode=True, sort_keys=False, width=1000).strip()
    header = (
        f"---\nsource_id: {source_id}\n{title_line}\nowner: {owner}\n"
        f"allowed_roles: [{roles}]\nvalid_from: {valid_from}\n---\n\n"
    )
    return f"{source_id}.md", header + body.strip() + "\n"


def part_notes() -> Iterator[tuple[str, str]]:
    for old, new, supplier, appliance, reason, change, price, days, day in PARTS:
        needed = "It fits without other changes." if change == "none" else f"Fitting it also needs {change}."
        body = f"""
This note is for the service centre and the spare parts desk.

## Replacement
{supplier} has withdrawn part {old} for the {appliance}. Part {new} takes its place, because {reason}. {needed}

## Ordering
Part {new} costs INR {price} and arrives {days} days after the order. Stock of {old} can be used up for repairs outside warranty only.
"""
        yield _document(
            f"part-note-{old.lower()}", f"Supplier Note: {supplier} {old}", "Supply Chain", "staff", day, body
        )


def store_sheets() -> Iterator[tuple[str, str]]:
    for store in STORES:
        extension, parking, floors, area, transit, service = STORE_FACTS[store.code]
        opened = f"{store.opened_on.day} {store.opened_on:%B %Y}"
        body = f"""
Facts about the {store.name} store, {store.city}, with the code {store.code}.

## Location
The store is in {store.name}, {store.city}, {store.state}, and belongs to the {store.region} region. It opened on {opened}. The nearest public transport is {transit}. The car park has {parking} spaces.

## Building and services
The store has {area:,} square feet of sales area on {floors} floor{"s" if floors > 1 else ""}. It offers {service}. The duty manager answers on internal extension {extension}.
"""
        yield _document(
            f"store-{store.code.lower()}",
            f"Store Sheet: {store.name}, {store.city}",
            "Store Operations",
            "staff",
            "2026-01-01",
            body,
        )


def table_descriptions() -> Iterator[tuple[str, str]]:
    for table, (name, summary, columns) in TABLES.items():
        rows = "\n".join(f"- `{column}`: {text}" for column, text in columns.items())
        body = f"{summary}\n\n## Columns\n{rows}\n\n## Refresh\nThe table is rebuilt every day at 05:30."
        yield _document(
            f"table-{table.replace('_', '-')}",
            f"Table gold.{table}: {name}",
            "Data Platform",
            "staff",
            "2025-01-01",
            body,
        )


def metric_definitions() -> Iterator[tuple[str, str]]:
    units = {"inr": "Indian rupees", "percent": "percent", "count": "a whole number"}
    for metric in CATALOG.values():
        body = f"""
## Definition
{metric.description}

## Use
The unit is {units[metric.unit]}. The metric can be filtered by city and by product category. The start date is included and the end date is excluded.
"""
        yield _document(
            f"metric-{metric.name.replace('_', '-')}",
            f"Metric Definition: {metric.title}",
            "Data Platform",
            "staff",
            "2025-01-01",
            body,
        )


def generated_documents() -> dict[str, str]:
    return dict([*part_notes(), *store_sheets(), *table_descriptions(), *metric_definitions()])


def main() -> None:
    for name, text in generated_documents().items():
        (DOCUMENTS / name).write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
