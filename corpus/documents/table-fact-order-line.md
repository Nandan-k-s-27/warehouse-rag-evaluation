---
source_id: table-fact-order-line
title: 'Table gold.fact_order_line: Order lines'
owner: Data Platform
allowed_roles: [staff]
valid_from: 2025-01-01
---

One row for every product on an order. Use it for sales, units, discounts and cost.

## Columns
- `order_id, line_number`: Together they identify a row.
- `order_date`: The day the customer placed the order, in Indian time. Reports use this date.
- `gross_amount`: Quantity multiplied by the list price, before any discount.
- `discount_amount`: Every reduction on the line, including coupons and price matches.
- `cost_amount`: What we paid for the goods. Only finance and store managers see figures built on it.
- `channel`: 'store' for the till and 'online' for the app and the website.

## Refresh
The table is rebuilt every day at 05:30.
