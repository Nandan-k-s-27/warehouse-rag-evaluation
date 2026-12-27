---
source_id: table-dim-store
title: 'Table gold.dim_store: Stores'
owner: Data Platform
allowed_roles: [staff]
valid_from: 2025-01-01
---

One row for each of the twelve stores. Online orders belong to the store that ships them.

## Columns
- `store_code`: City code and number, for example PNQ-01.
- `city`: The city used by the city filter of every metric.
- `region`: West, South, North or East.
- `opened_on`: First trading day.

## Refresh
The table is rebuilt every day at 05:30.
