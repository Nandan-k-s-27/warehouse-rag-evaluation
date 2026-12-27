---
source_id: table-dim-product
title: 'Table gold.dim_product: Products'
owner: Data Platform
allowed_roles: [staff]
valid_from: 2025-01-01
---

One row for each product. Prices are current; the price that was charged is in the order lines.

## Columns
- `sku`: Stock number. The first two letters show the category, for example EL for electronics.
- `category`: Electronics, Home Appliances, Furniture, Apparel, Grocery or Toys.
- `list_price`: Current price in INR with tax.
- `unit_cost`: Current purchase cost in INR.

## Refresh
The table is rebuilt every day at 05:30.
