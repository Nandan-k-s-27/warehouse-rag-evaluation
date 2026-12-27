/*
name: units_sold
title: Units sold
unit: count
allowed_roles: [staff]
phrases: [units sold, how many units, items sold, pieces sold, quantity sold, units did we]
description: >-
  Total quantity on order lines, before returns, by order date.
*/
SELECT COALESCE(SUM(l.quantity), 0) AS value,
       COUNT(*) AS source_rows
FROM gold.fact_order_line AS l
JOIN gold.dim_store AS s USING (store_key)
JOIN gold.dim_product AS p USING (product_key)
WHERE l.order_date >= %(start)s AND l.order_date < %(end)s
  AND (%(city)s::text IS NULL OR s.city = %(city)s)
  AND (%(category)s::text IS NULL OR p.category = %(category)s);
