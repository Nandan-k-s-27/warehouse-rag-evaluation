/*
name: active_customers
title: Active customers
unit: count
allowed_roles: [staff]
phrases: [active customers, how many customers, number of customers, unique customers, distinct customers, unique shoppers]
description: >-
  Number of distinct customers with at least one order in the period.
*/
SELECT COUNT(DISTINCT l.customer_key) AS value,
       COUNT(*) AS source_rows
FROM gold.fact_order_line AS l
JOIN gold.dim_store AS s USING (store_key)
JOIN gold.dim_product AS p USING (product_key)
WHERE l.order_date >= %(start)s AND l.order_date < %(end)s
  AND (%(city)s::text IS NULL OR s.city = %(city)s)
  AND (%(category)s::text IS NULL OR p.category = %(category)s);
