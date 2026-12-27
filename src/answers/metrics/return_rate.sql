/*
name: return_rate
title: Return rate
unit: percent
allowed_roles: [staff]
phrases: [return rate, share of units returned, percentage of items returned, percent of items returned, how much is returned]
description: >-
  Units returned divided by units sold, in percent, for orders placed in the period. Recent periods can still rise, because customers may return items later.
*/
SELECT ROUND(100.0 * COALESCE(SUM(r.quantity_returned), 0) / NULLIF(SUM(l.quantity), 0), 2) AS value,
       COUNT(*) AS source_rows
FROM gold.fact_order_line AS l
JOIN gold.dim_store AS s USING (store_key)
JOIN gold.dim_product AS p USING (product_key)
LEFT JOIN gold.fact_return AS r USING (order_id, line_number)
WHERE l.order_date >= %(start)s AND l.order_date < %(end)s
  AND (%(city)s::text IS NULL OR s.city = %(city)s)
  AND (%(category)s::text IS NULL OR p.category = %(category)s);
