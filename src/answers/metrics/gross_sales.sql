/*
name: gross_sales
title: Gross sales
unit: inr
allowed_roles: [staff]
phrases: [gross sales, gross revenue, sales before discount, sales before discounts]
description: >-
  Order value at list price, before discounts and refunds, in INR, by order date.
*/
SELECT COALESCE(SUM(l.gross_amount), 0) AS value,
       COUNT(*) AS source_rows
FROM gold.fact_order_line AS l
JOIN gold.dim_store AS s USING (store_key)
JOIN gold.dim_product AS p USING (product_key)
WHERE l.order_date >= %(start)s AND l.order_date < %(end)s
  AND (%(city)s::text IS NULL OR s.city = %(city)s)
  AND (%(category)s::text IS NULL OR p.category = %(category)s);
