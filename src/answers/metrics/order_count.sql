/*
name: order_count
title: Orders
unit: count
allowed_roles: [staff]
phrases: [how many orders, number of orders, order count, orders did we]
description: >-
  Number of distinct orders placed, by order date. With a category filter, an order counts if it has at least one line in that category.
*/
SELECT COUNT(DISTINCT l.order_id) AS value,
       COUNT(*) AS source_rows
FROM gold.fact_order_line AS l
JOIN gold.dim_store AS s USING (store_key)
JOIN gold.dim_product AS p USING (product_key)
WHERE l.order_date >= %(start)s AND l.order_date < %(end)s
  AND (%(city)s::text IS NULL OR s.city = %(city)s)
  AND (%(category)s::text IS NULL OR p.category = %(category)s);
