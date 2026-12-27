/*
name: average_order_value
title: Average order value
unit: inr
allowed_roles: [staff]
phrases: [average order value, aov, average basket, average bill, basket size]
description: >-
  Gross sales less discounts, divided by the number of distinct orders, in INR. Refunds are not subtracted.
*/
SELECT ROUND(SUM(l.gross_amount - l.discount_amount) / NULLIF(COUNT(DISTINCT l.order_id), 0), 2) AS value,
       COUNT(*) AS source_rows
FROM gold.fact_order_line AS l
JOIN gold.dim_store AS s USING (store_key)
JOIN gold.dim_product AS p USING (product_key)
WHERE l.order_date >= %(start)s AND l.order_date < %(end)s
  AND (%(city)s::text IS NULL OR s.city = %(city)s)
  AND (%(category)s::text IS NULL OR p.category = %(category)s);
