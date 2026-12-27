---
source_id: table-fact-return
title: 'Table gold.fact_return: Returns'
owner: Data Platform
allowed_roles: [staff]
valid_from: 2025-01-01
---

One row for each order line that came back, fully or in part. A line can be returned once.

## Columns
- `return_date`: The day the item reached the store. It can fall in a later month than the order.
- `quantity_returned`: Never more than the quantity that was sold.
- `refund_amount`: Money paid back, after the discount that the customer had received.
- `reason`: One of: damaged, wrong item, changed mind, not as described, size or fit.

## Refresh
The table is rebuilt every day at 05:30.
